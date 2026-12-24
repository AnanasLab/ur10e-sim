# Установка и открытие сцены

## На robot-lab

Установленный проект расположен в `/home/robot/sorbonne-sim`. Переустанавливать Isaac Sim и Blender не требуется. Для рендера используйте сеанс с доступом к RTX 5090. Команды выполняются по SSH в обычном терминале, графический рабочий стол не нужен.

```bash
cd /home/robot/sorbonne-sim
.venv/bin/python -m tools.check_install
./bin/sorbonne --scene empty --engine mujoco --quality off --steps 1
./bin/sorbonne --scene empty --engine isaac --quality off --steps 1
```

Общая проверка четырёх камер, куба и шара занимает одну секунду модельного времени. Первый запуск занимает дольше из-за создания контекста и загрузки ресурсов.

```bash
./bin/sorbonne --engine mujoco --scene drop --quality studio --output results/demo-mj
./bin/sorbonne --engine isaac --scene drop --quality studio --output results/demo-px
```

В каталогах `000015` лежат PNG для каждой камеры и JSON с диагностикой. Имя без суффикса обозначает RGB агента. Суффикс `-raw` обозначает RGB рендера до дополнительной коррекции камеры. Размер соответствует сетке агента. Для доступа к исходному разрешению через Python есть `render(raw="native")`.

## Автономная копия на совместимом Linux

Сборка находится в `/home/robot/sorbonne-sim/release/sorbonne-linux-x86_64.tar.zst`. Рядом записана контрольная сумма. На Mac переносить архив для просмотра не требуется. Внутри есть готовые модели, текстуры, ресурсы комнаты, профили камер, код, локальные пакеты Python и Blender. Системные драйверы, Isaac Sim, исходные видеозаписи и исследовательские прогоны остаются отдельно.

Проверенная система — Ubuntu 24.04.2 LTS x86-64 с Python 3.12.3, модулем venv и NVIDIA EGL, Vulkan, CUDA и OptiX. Для распаковки нужны GNU tar и zstd. На другой машине путь к уже установленному Isaac Sim задаётся через `SORBONNE_ISAAC_PYTHON`. По умолчанию используется `$HOME/.local/opt/isaac-sim-6.2.0/app/python.sh`. Версия Kit записана в `results/install.json` после запуска проверки. Для стороннего Blender задайте `SORBONNE_BLENDER` с полным путём к исполняемому файлу.

Пример распаковки в новый каталог на сервере.

```bash
cd /home/robot/sorbonne-sim/release
sha256sum -c sorbonne-linux-x86_64.tar.zst.sha256
dest=$(mktemp -d /home/robot/sorbonne-sim/cache/copy.XXXXXXXX)
tar --zstd -xf sorbonne-linux-x86_64.tar.zst -C "$dest"
cd "$dest/sorbonne"
bash tools/bootstrap.sh
.venv/bin/python -m examples.drop mujoco --quality fast
.venv/bin/python -m examples.drop isaac --quality fast
```

`bootstrap.sh` проверяет внутренний `SHA256SUMS`, создаёт приватное окружение, запускает pip с `--no-index` и проверяет падение куба. Установка в системный Python не требуется. По умолчанию интерпретатор берётся из `/usr/bin/python3.12`, окружение создаётся в `.venv`. Для переопределения служат `PYTHON312` и `SORBONNE_VENV`. При использовании другого окружения сохраните переменную для `bin/sorbonne`. Проверка читает доступные устройства и сохраняет версии в `results/install.json`.

Пакет рассчитан на доверенные локальные ресурсы проекта. Меши `visual.pkl` и `surround/proxy.pkl` должны поступать из проверенной сборки. Файлы эпизодов имеют отдельный формат JSON. Логи и промежуточные файлы создаются в `logs`, `cache`, `artifacts/msh` и `results`. Проекту нужен доступ на запись в эти каталоги.

## Как открыть штатные сцены

```bash
.venv/bin/python -m examples.native mujoco empty stand drop chess chess_led
.venv/bin/python -m examples.native isaac empty stand drop chess chess_led
```

В `scenes/mujoco` находятся MJCF и соседние каталоги мешей и текстур. В `scenes/isaac` находятся USD, `room.usdc` и текстуры. При копировании переносите каталог целиком. В standalone-проверке сцена доходит до 240 шагов и выдаёт четыре исходных RGB. Результаты сохраняются в `results/exports`. Уровни экспозиции и специальная оптика агента настраиваются обёрткой. В штатном просмотрщике без неё изображение может отличаться. В экспортированных сценах рука зафиксирована. Для воспроизведения команд есть `--scene replay`.

## Интерактивное сравнение с Mac

Старый внешний просмотрщик Compare.command поставлялся отдельно с отчётом. Здесь оставлены исходники движков и контрольные таблицы.

На сервере запускается отдельное приложение на loopback. Соединение идёт через локальное перенаправление SSH с ключом одного сеанса. Адрес нельзя передавать другим пользователям. В браузер загружаются выбранные изображения WebP, при воспроизведении используются превью. Для расчёта метрик на сервере использованы исходные RGB. Скачивание самого архива сцены, NPZ и видео не требуется.

