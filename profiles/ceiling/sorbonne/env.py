"""Synchronous four-camera environment. Only step() advances time."""

from .model import *
from copy import deepcopy
from dataclasses import replace
from time import perf_counter as clock


class Replay:
    """Hold, or linearly sample a pose at each of the next n substeps."""

    def reset(self):
        pass

    def state(self):
        return deepcopy(self.__dict__)

    def load(self, state):
        self.__dict__ = deepcopy(state)

    def decode(self, action, q, pre, offsets):
        if action is None:
            return q, pre, offsets
        if not isinstance(action, dict):
            raise TypeError("Use None or a mapping")
        if set(action) - {"q", "pre", "cameras"}:
            raise ValueError("Unknown action key")
        q, p = check(action.get("q", q), action.get("pre", pre))
        updates = action.get("cameras", {})
        if not set(updates) <= set(CAMERAS):
            raise ValueError("Unknown camera")
        return q.copy(), p, dict(offsets, **{k: asmat(v) for k, v in updates.items()})


class Task:
    """Override reset(rng,options) and transition(observation,diagnostics).

    transition returns reward, terminated, truncated, and per-task diagnostics.
    Nontrivial external task state can be saved by overriding state() and load().
    """

    def reset(self, rng, options):
        return options

    def transition(self, obs, info):
        return 0.0, False, False, {}

    def state(self):
        return deepcopy(self.__dict__)

    def load(self, state):
        self.__dict__ = deepcopy(state)


class Env:
    """One headless synchronous environment. Use as a context manager.

    The default action holds still. An optional Replay instance supplies the
    mapping to prescribed joint poses. Only step() advances an active episode.
    """

    def __init__(self, config=None, task=None, adapter=None):
        self.cfg = c = config or Config()
        self.task = task if task is not None else Task()
        self.adapter = adapter if adapter is not None else Replay()
        self.n = c.physics_hz // c.hz
        self.closed = False
        self.ready = False
        self.renderer = None
        self.quality = c.quality
        self.led = c.led
        self.client = None
        if c.engine == "isaac":
            from .kit import Kit

            self.backend = self.client = Kit(c)
        else:
            from .mj import Backend

            self.backend = Backend(c)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _active(self):
        if self.closed or not self.ready:
            raise RuntimeError("reset() required on an open environment")

    def reset(self, seed=None, options=None):
        """Start or restore an episode and return (observation, diagnostics)."""
        if self.closed:
            raise RuntimeError("closed")
        if options is not None and not isinstance(options, dict):
            raise ValueError("Expected an options mapping")
        if options and "state" in options:
            if len(options) > 1 or seed is not None:
                raise ValueError("state includes seed and initial options")
            return self.restore(options["state"])
        if hasattr(self.adapter, "reset"):
            self.adapter.reset()
        self.seed = self.cfg.seed if seed is None else check_seed(seed)
        self.rng = np.random.default_rng(self.seed)
        opts = self.task.reset(self.rng, deepcopy(options or {}))
        if not isinstance(opts, dict):
            raise ValueError("Task.reset must return an options mapping")
        opts.setdefault("objects", deepcopy(self.cfg.objects))
        self.initial = deepcopy(opts)
        self._begin(opts)
        return self._observe()

    def _begin(self, opts):
        self.ready = False
        self.restored_by = None
        if set(opts) - {"q", "pre", "cameras", "objects", "board", "clock", "clock_pressed", "pieces"}:
            raise ValueError("Unknown reset option")
        if not set(opts.get("cameras", {})) <= set(CAMERAS):
            raise ValueError("Unknown camera name")
        self.history = []
        self.tick = 0
        self.q, self.pre = check(opts.get("q", Q0), opts.get("pre", 0))
        self.q = self.q.copy()
        self.qd = np.zeros(6)
        self.offsets = {k: asmat(v) for k, v in opts.get("cameras", {}).items()}
        self.links = last(fk(self.q, self.pre))
        self.specs = objects(self.cfg, opts)
        self.truth = self.backend.reset(self.specs, self.links)
        self.ready = True
        self._invalidate()
        if self.renderer is not None:
            self.renderer.reset(self.specs)

    def _invalidate(self):
        self._rgb = None
        self._raw = None
        self.times = {}
        self.cams = cameras(self.links, self.offsets)

    def _advance(self, cmd):
        q, p, offsets = cmd
        if not self.cfg.robot and (not np.array_equal(q, self.q) or p != self.pre):
            raise ValueError("Robot disabled")
        self.qd = (q - self.q) * self.cfg.hz
        frames = None
        if not np.array_equal(q, self.q) or p != self.pre:
            s = np.arange(1, self.n + 1) / self.n
            frames = fk(self.q + s[:, None] * (q - self.q), self.pre + s * (p - self.pre))
            self.links = last(frames)
        if (
            offsets is not self.offsets
            and offsets.keys() == self.offsets.keys()
            and all(np.array_equal(v, self.offsets[k]) for k, v in offsets.items())
        ):
            offsets = self.offsets
        self.truth = self.backend.advance(self.n, frames)
        self.tick += self.n
        self.q, self.pre, self.offsets = q, p, offsets
        if self.history and frames is None and offsets is self.history[-1][1][2]:
            self.history[-1][0] += 1
        else:
            self.history.append([1, (q, p, offsets)])
        self._invalidate()

    @property
    def time(self):
        return self.tick / self.cfg.physics_hz

    def step(self, action=None):
        """Advance 1/hz seconds. Return observation, reward, terminated, truncated, info."""
        self._active()
        t = clock()
        if type(self.adapter) is Replay:
            cmd = self.adapter.decode(action, self.q, self.pre, self.offsets)
        else:
            q, p, updates = self.adapter.decode(action, self.q.copy(), self.pre, deepcopy(self.offsets))
            q, p = check(q, p)
            if not set(updates) <= set(CAMERAS):
                raise ValueError("Bad camera name from adapter")
            cmd = (q.copy(), p, {k: asmat(v) for k, v in updates.items()})
        self._advance(cmd)
        self.times["physics"] = clock() - t
        obs, info = self._observe()
        r, end, limit, extra = self.task.transition(obs, info)
        info["task"] = extra
        return obs, float(r), bool(end), bool(limit), info

    def observe(self):
        """Read the current observation and info without calling the task or stepping."""
        self._active()
        return self._observe()

    def _observe(self):
        stamp = dict(tick=self.tick, time_s=self.time, frame_id=self.tick // self.n)
        rgb = self.render() if self.quality != "off" and self.cfg.cameras else {}
        obs = dict(**stamp, rgb=rgb, frames={k: stamp.copy() for k in rgb})
        if self.cfg.robot:
            obs.update(
                q=self.q.copy(),
                qd=self.qd.copy(),
                pre=self.pre,
                gap_m=gap(self.links),
                finger_rad=angle(self.pre),
            )
        return obs, self.diagnostics()

    def diagnostics(self):
        """Read a copy of the current simulator state and calibration without acquiring an image."""
        self._active()
        stamp = dict(tick=self.tick, time_s=self.time, frame_id=self.tick // self.n)
        return dict(
            **stamp,
            seed=self.seed,
            engine=self.cfg.engine,
            visual_profile=dict(background=getattr(self.renderer,"bgmode",None),
                                appearance_seed=self.cfg.appearance_seed,
                                camera_profile=bool(getattr(getattr(self.renderer,"color",None),"enabled",False))),
            **deepcopy(self.truth),
            robot=dict(
                q=self.q.copy(),
                qd=self.qd.copy(),
                pre=self.pre,
                gap_m=gap(self.links),
                finger_rad=angle(self.pre),
                joints=JOINTS,
            )
            if self.cfg.robot
            else None,
            restored_by=self.restored_by,
            quality=self.quality,
            led=self.led,
            dt=1 / self.cfg.physics_hz,
            substeps=self.n,
            contact_sample=(
                "current_pose"
                if self.cfg.engine == "mujoco"
                else "last_substep"
                if self.tick
                else "unavailable_at_reset"
            ),
            contact_ticks=(
                (self.tick, self.tick)
                if self.cfg.engine == "mujoco"
                else (self.tick - 1, self.tick)
                if self.tick
                else None
            ),
            links=deepcopy(self.links) if self.cfg.robot else {},
            cameras={k: dict(**deepcopy(RIG[k]), T=self.cams[k].copy()) for k in self.cfg.cameras},
            timings_s=self.times.copy(),
        )

    def stand_clearances(self, range_m=0.01):
        """Geometric separation for replay links near static parts. This does not apply forces."""
        self._active()
        if not self.cfg.robot:
            return []
        if getattr(self, "_probe", None) is None:
            from .proximity import StandProbe

            self._probe = StandProbe()
        return self._probe.query(self.links, range_m)

    def state(self, *, cache=True):
        """Isolated episode snapshot. The full portable replay log is always retained."""
        self._active()
        snapshot = deepcopy(
            dict(
                version=2,
                engine=self.cfg.engine,
                physics_hz=self.cfg.physics_hz,
                hz=self.cfg.hz,
                robot=self.cfg.robot,
                chess=self.cfg.chess,
                seed=self.seed,
                initial=self.initial,
                commands=self.history,
                task=self.task.state(),
                task_type=type(self.task).__qualname__,
                adapter_type=type(self.adapter).__qualname__,
                adapter=self.adapter.state()
                if hasattr(self.adapter, "state")
                else deepcopy(getattr(self.adapter, "__dict__", {})),
                rng=self.rng.bit_generator.state,
                tick=self.tick,
                q=self.q,
                pre=self.pre,
                objects=self.truth["objects"],
            )
        )
        if cache and self.cfg.engine == "mujoco":
            from .snapshot import checkpoint_digest

            payload = dict(self.backend.checkpoint(), qd=self.qd.copy(), links=deepcopy(self.links))
            snapshot["checkpoint"] = payload
            snapshot["checkpoint_digest"] = checkpoint_digest(snapshot, payload)
        return snapshot

    def save(self, path, *, cache=True):
        """Atomically save a versioned episode, returning its payload SHA-256 digest."""
        from .snapshot import save_state

        return save_state(path, self.state(cache=cache))

    def _resume(self, state):
        if self.cfg.engine != "mujoco" or not isinstance(state.get("checkpoint"), dict):
            return False
        from .snapshot import checkpoint_digest

        cache = state["checkpoint"]
        if state.get("checkpoint_digest") != checkpoint_digest(state, cache):
            return False
        truth = self.backend.resume(cache, state["tick"] / self.cfg.physics_hz)
        if truth is None:
            self._begin(self.initial)
            return False
        self.truth = truth
        self.tick = state["tick"]
        self.history = deepcopy(state["commands"])
        if self.history:
            self.q, self.pre, self.offsets = self.history[-1][1]
        self.qd = cache["qd"].copy()
        self.links = deepcopy(cache["links"])
        self._invalidate()
        return True

    def restore(self, state, *, replay=False):
        """Resume from the matching native checkpoint or replay the complete history."""
        if self.closed:
            raise RuntimeError("closed")
        if isinstance(state, (str, Path)):
            from .snapshot import load_state

            state = load_state(state)
        required = {
            "version",
            "task_type",
            "adapter_type",
            "engine",
            "physics_hz",
            "hz",
            "robot",
            "chess",
            "seed",
            "initial",
            "commands",
            "rng",
            "task",
            "adapter",
            "tick",
            "q",
            "pre",
            "objects",
        }
        if not isinstance(state, dict) or not required <= state.keys():
            raise ValueError("Missing episode fields")
        if (
            state["version"] != 2
            or state["task_type"] != type(self.task).__qualname__
            or state["adapter_type"] != type(self.adapter).__qualname__
            or any(
                state[k] != getattr(self.cfg, k)
                for k in ("engine", "physics_hz", "hz", "robot", "chess")
            )
        ):
            raise ValueError("Incompatible state")
        if not isinstance(state["tick"], int) or state["tick"] < 0 or state["tick"] % self.n:
            raise ValueError("Invalid tick in episode")
        groups = state["commands"]
        if (
            not isinstance(groups, list)
            or any(
                not isinstance(g, (tuple, list)) or len(g) != 2 or type(g[0]) is not int or g[0] <= 0
                for g in groups
            )
            or sum(g[0] for g in groups) != state["tick"] // self.n
        ):
            raise ValueError("Invalid action history")
        for _, cmd in groups:
            if (
                not isinstance(cmd, (tuple, list))
                or len(cmd) != 3
                or not isinstance(cmd[2], dict)
                or not set(cmd[2]) <= set(CAMERAS)
            ):
                raise ValueError("Invalid replay command")
            check(*cmd[:2])
            for t in cmd[2].values():
                asmat(t)
        check(state["q"], state["pre"])
        self.seed = check_seed(state["seed"])
        self.initial = deepcopy(state["initial"])
        self._begin(self.initial)
        if not replay and self._resume(state):
            self.restored_by = "mjSTATE_INTEGRATION"
        else:
            for count, cmd in deepcopy(state["commands"]):
                for _ in range(count):
                    self._advance(cmd)
            self.restored_by = "replay"
        if hasattr(self.adapter, "load"):
            self.adapter.load(deepcopy(state["adapter"]))
        elif hasattr(self.adapter, "__dict__"):
            self.adapter.__dict__ = deepcopy(state["adapter"])
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = state["rng"]
        self.task.load(deepcopy(state["task"]))
        if (
            state["tick"] != self.tick
            or not np.array_equal(state["q"], self.q)
            or state["pre"] != self.pre
        ):
            raise ValueError("Replay length or pose mismatch")
        if set(self.truth["objects"]) != set(state["objects"]):
            raise ValueError("Replay objects differ")
        for k, r in self.truth["objects"].items():
            if not np.allclose(
                r["pose"], state["objects"][k]["pose"], rtol=0.0, atol=2.0e-6
            ) or not np.allclose(r["velocity"], state["objects"][k]["velocity"], rtol=0.0, atol=2.0e-5):
                raise ValueError("Replay diverged at " + k + ". Use the same model and physics build.")
        return self._observe()

    def configure_render(self, quality=None, led=None, cameras=None):
        """Switch quality, illumination or cameras at the current simulation tick."""
        if self.closed:
            raise RuntimeError("closed")
        if quality is not None:
            validate_mode(quality, self.cfg.engine)
        if led is not None and type(led) is not bool:
            raise ValueError("led must be boolean")
        new = replace(
            self.cfg,
            quality=self.quality if quality is None else quality,
            led=self.led if led is None else led,
            cameras=self.cfg.cameras
            if cameras is None
            else ((cameras,) if isinstance(cameras, str) else tuple(cameras)),
        )
        if (new.quality, new.cameras, new.led) == (self.quality, self.cfg.cameras, self.led):
            return
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.cfg = new
        self.quality = new.quality
        self.led = new.led
        if self.ready:
            self._invalidate()

    def render(self, cameras=None, raw=False):
        """Return RGB uint8 [H,W,3]. raw=True gives pinhole RGB on the agent grid.
        raw='native' returns original renderer resolution, without enlargement.
        """
        self._active()
        if type(raw) is not bool and not (isinstance(raw, str) and raw == "native"):
            raise ValueError("raw must be False, True or 'native'")
        names = (
            self.cfg.cameras
            if cameras is None
            else (cameras,)
            if isinstance(cameras, str)
            else tuple(cameras)
        )
        if not set(names) <= set(self.cfg.cameras):
            raise ValueError("Unavailable camera")
        if self.quality == "off" or not names:
            return {}
        if self._rgb is None:
            from .render import Renderer

            if self.renderer is None:
                self.renderer = Renderer(self)
                try:
                    self.renderer.reset(self.specs)
                except BaseException:
                    self.renderer.close()
                    self.renderer = None
                    raise
            self._raw, self._rgb, t = self.renderer.capture(
                self.links, self.cams, self.truth["objects"]
            )
            self.times.update(t)
            for x in (*(self._raw or {}).values(), *self._rgb.values()):
                x.flags.writeable = False
        if raw and self._raw is None:
            start = clock()
            self._raw = self.renderer.pinholes()
            self.times["debug_pinholes"] = clock() - start
            for x in self._raw.values():
                x.flags.writeable = False
        if raw == "native" and self.quality not in CUDA_MODES:
            return {k: self.renderer.native[k] for k in names}
        return {k: (self._raw if raw else self._rgb)[k] for k in names}

    def close(self):
        if self.closed:
            return
        try:
            if self.renderer:
                self.renderer.close()
        finally:
            self.backend.close()
            self.renderer = self.backend = self.client = self._rgb = self._raw = self._probe = None
            self.history = []
            self.truth = {}
            self.specs = {}
            self.initial = {}
            self.closed = True
            self.ready = False

