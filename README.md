# UR10e · Цифровой двойник Sorbonne

<!-- film-start -->
<p align="center"><a href="https://github.com/AnanasLab/ur10e-sim/releases/download/gallery-v1/rig-rev2.mp4"><img src="media/demo.gif" alt="Камеры и захват в модели Sorbonne"></a><br><sub>Камеры и захват в модели Sorbonne</sub></p>

**[▶ Скачать демо](https://github.com/AnanasLab/ur10e-sim/releases/download/gallery-v1/rig-rev2.mp4)** &nbsp; · &nbsp; **[Галерея · 13 видео](GALLERY.md)** &nbsp; · &nbsp; [Все файлы](https://github.com/AnanasLab/ur10e-sim/releases/tag/gallery-v1)

<sub>ANANASLAB &nbsp; / &nbsp; UR10e</sub> &nbsp; [Шахматы](https://github.com/AnanasLab/ur10e-chess) &nbsp; · &nbsp; [Зимний хакатон](https://github.com/AnanasLab/ur10e-winter) &nbsp; · &nbsp; [Настольный теннис](https://github.com/AnanasLab/ur10e-pingpong)
<!-- film-end -->

**Один стенд · Два физических движка · Четыре синхронных ракурса**

[Python API](docs/api.md) · [Камеры D415](docs/D415.md) · [Контроль геометрии](proof/verified.json) · [Скорость рендеринга](docs/benchmarks/speed-quality.csv)

Здесь можно воспроизвести движение руки, проверить контакты предметов и сравнить кадры MuJoCo и Isaac Sim. Для сравнения физики оба решателя могут передавать состояние одному рендереру. Для сравнения графики можно оставить движение неизменным и переключать рендереры.

## Первый эксперимент на Mac или Linux

Понадобится Python 3.12. В репозитории уже есть геометрия контактов, параметры камер и эталонное движение. Следующие команды выполняются локально, без рендеринга и без связи с роботом.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-offline.txt
export MUJOCO_GL=disable
.venv/bin/python -m sorbonne --engine mujoco --scene drop --quality off --steps 15
.venv/bin/python -m sorbonne --engine mujoco --scene replay --quality off --steps 15
```

В первом опыте на стол падают куб и шар. Во втором робот проходит записанную траекторию над шахматной доской. Положение звеньев задаётся кинематически, а предметы участвуют в динамике. В обеих сценах одна модельная секунда даёт 15 наблюдений и 240 шагов физики.

| Контроль на Mac, MuJoCo 4.0.1 | Объекты | Контакты в последнем кадре | Время модели |
|---|---:|---:|---:|
| drop | 2 | 5 | 1 с |
| replay | 34 | 128 | 1 с |

Это результаты двух отдельных запусков при переносе. Число контактов может зависеть от версии решателя. Для собственной задачи начните с [примера сброса и награды](examples/drop.py).

## Из чего складывается наблюдение

```mermaid
flowchart LR
  A[Сцена и команда] --> B[Env]
  B --> C[MuJoCo]
  B --> D[Isaac Sim · PhysX]
  C --> E[Позы и контакты]
  D --> E
  E --> F[Рендерер]
  F --> G[Оптика и цвет]
  E --> H[Состояние]
  G --> I[RGB четырёх камер]
```

| Путь | Назначение |
|---|---|
| [sorbonne/env.py](sorbonne/env.py) · [model.py](sorbonne/model.py) | Общий шаг среды, координаты, камеры и объекты |
| [mj.py](sorbonne/mj.py) · [physx.py](sorbonne/physx.py) | Динамика и контакты в двух решателях |
| [artifacts](artifacts) · [code](code) | Геометрия и сборка профиля двух D415, используемого серверной ссылкой current на момент переноса |
| [profiles](profiles) | Предыдущая модель, эксперименты с оптикой и [гибридный рендер D405](profiles/ceiling/reports/frames.csv) |
| [tests](tests) · [proof](proof) | Проверки контактов, систем координат, сохранения состояния и экспорта |
| [tools](tools) · [source/Isaac](source/Isaac) | Подготовка данных, экспорт сцен и постобработка камер |

Сохранена и [базовая версия пакета](profiles/atlas/sorbonne) до изменения профиля. В каталогах экспериментов файлы kitmethods.py служат фрагментами для patch.py. Старые профили и утилиты сборки рассчитаны на исходное серверное дерево.

## Что показывают серверные замеры

В [архивном тесте](docs/benchmarks/endurance.csv) каждая стандартная конфигурация прошла 9 000 шагов за 600 модельных секунд после прогрева. Это измерения базовой сборки на RTX 5090. При переносе на GitHub рендер на GPU повторно не запускался.

| Физика | Рендерер | Средняя частота |
|---|---|---:|
| MuJoCo | Studio | 51,62 Гц |
| Isaac Sim | Studio | 37,47 Гц |
| Isaac Sim | RTX Speed | 17,23 Гц |

У [шахматной сцены D415](proof/verified.json) в обоих экспортированных форматах 619 коллайдеров и 1 598 400 треугольников. Такое совпадение подтверждает состав экспорта. Проверку физики проводят отдельно по [контактам](docs/benchmarks/contacts.csv).

## Полный профиль на сервере

В Git попали исходники и 144 ресурса с [контрольными суммами](assets.sha256). Ещё 547 файлов рендера и готовых экспортов перечислены в [external.sha256](external.sha256). Для восстановления запустите из отдельного клона на сервере с доверенной исходной сборкой

```bash
sha256sum --quiet -c assets.sha256
python3.12 restore_assets.py ~/sorbonne-sim/results/ur10e-d415 --check-only
python3.12 restore_assets.py ~/sorbonne-sim/results/ur10e-d415
sha256sum --quiet -c external.sha256
```

Скрипт сверяет SHA-256 перед добавлением файлов и останавливается при несовпадении. Он не заменяет локальные изменения. Сборки Isaac Sim, библиотеки GPU, исходные сканы и SDK устанавливаются отдельно. Для тяжёлого рендера нужны также системные зависимости и нативные модули из [исходной инструкции](docs/install.md). [Архивное руководство](docs/ORIGINAL.md) описывает полную лабораторную установку с внешними отчётами.


## Настройка путей

В открытой версии `robot-lab`, `/home/robot` и `/Users/user` служат примерами. Укажите собственные пути и псевдонимы в локальной конфигурации. Офлайн-проверки не требуют доступа к стенду.
