# Lite6 + ACT: jeden klocek, średni obszar startowy

Aktualna gałąź: `single-cube-medium-workspace`. Czerwony klocek startuje losowo w prostokącie X=0.20..0.30 m i Y=-0.16..-0.04 m (10×12 cm). Zielony cel pozostaje w punkcie (0.26, 0.12) m. Zadanie kończy się odłożeniem klocka i powrotem ramienia do HOME.

## Wynik ewaluacji

Model `act-lite6-medium-workspace` ukończył pełne zadanie w 35 z 50 prób (70%) dla seedów 2000–2049, spoza seedów zbierania danych. W 11 próbach podniósł klocek, ale nie zakończył z nim na celu; w 4 nie podniósł klocka. Limit wynosił 60 sekund symulacji na próbę. Pełny sukces wymagał podniesienia, odłożenia i powrotu do HOME. Podsumowanie dołączono w `experiments/medium-workspace-evaluation.json`.

## Aktualne ustawienia

- 150 udanych demonstracji.
- Trzy kamery RGB 256×256, 50 FPS. Kamery front/top pochodzą ze sprawdzonego wariantu wąskiego; kadr close jest dopasowany do większego obszaru.
- Akcja ma 7 wartości: 6 zadanych pozycji przegubów w radianach i komendę siły chwytaka.
- ACT: chunk 100, wykonywanie 100 akcji, batch 16, podział 80/20, bazowo 80000 kroków i minimum 10 epok obliczane z rzeczywistego datasetu.
- Dataset: `annkols/lite6-medium-workspace-150`. Nowy model po treningu: `annkols/act-lite6-medium-workspace`.

## Instalacja i podgląd

Python3.12, Git i uv. Wszystkie polecenia uruchamiaj w katalogu projektu.

```powershell
uv sync --locked
uv run python scripts/fetch_robot.py
uv run python scripts/demo.py --seed 200
```

`demo.py` jest zaprogramowanym ekspertem. Ten sam seed odtwarza tę samą pozycję; kolejne seedy dają kolejne losowania. Wygenerowane sceny są wspólne: nie uruchamiaj jednocześnie kilku symulacji/nagrywań w tym samym katalogu.

## Nagrywanie nowego zbioru

Najpierw kontrola parametrów, bez nagrywania:

```powershell
uv run python scripts/record.py --dry-run
```

150 pełnych udanych epizodów, a po zakończeniu prywatna wysyłka:

```powershell
uv run python scripts/record.py --repo-id annkols/lite6-medium-workspace-150 --episodes 150 --push
```

Bez `--push` dane pozostają lokalnie. Wznowienie tego samego zbioru: dopisz `--resume`. Nie zmieniaj konfiguracji podczas nagrywania. Manifest `collection.json` przechowuje konfigurację, skrót, seedy i wyniki prób; nieudane próby są odrzucane. Dane trafią do `outputs/datasets/lite6-medium-workspace-150`.

## Trening i ocena

```powershell
uv run python scripts/train.py --print-command
```

To kontrola planu na zapisanym zbiorze, bez treningu. Właściwy trening przez `scripts/train.py --device cuda` wymaga dostępnego GPU i zapisanych danych. Skrypt nie publikuje modelu bez `--push` i `--model-repo`. Nowy model oceniamy dopiero po osobnym treningu i pobraniu wag:

```powershell
uv run python scripts/rollout.py --model models/act-lite6-medium-workspace --seed 200 --seconds 60
uv run python scripts/evaluate.py --model models/act-lite6-medium-workspace --episodes 20 --start-seed 2000
```

## Zachowany działający wariant

Pierwszy model działa w mniejszym obszarze 4×3 cm. Nie należy przedstawiać go jako modelu dla całego nowego obszaru 10×12 cm.

```powershell
uv run python scripts/rollout.py --model models/act-lite6-single-cube --task-config configs/task-narrow-verified.json --seed 2000 --seconds 60
```

Test rozszerzenia obszaru starego modelu wykorzystuje oddzielne `configs/task-medium-baseline.json` ze wszystkimi jego pierwotnymi kamerami, aby nie mieszać zmiany obszaru ze zmianą widoku.

## Modyfikowanie zadania i historia

- `configs/task.json`: aktualna scena, położenia, kamery i nazwy artefaktów.
- `configs/training.json`: aktualne parametry ACT.
- `scripts/view_scene.py`: generowanie MJCF.
- `scripts/demo.py`: ekspert do demonstracji.
- `scripts/record.py`: zapis danych LeRobot.
- `scripts/rollout.py`: lokalna polityka ACT; współrzędne obiektów służą wyłącznie ocenie.
- `experiments/registry.json`: warianty, gałęzie, hipotezy i wyniki.
