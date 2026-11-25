# Лабораторная работа № 2

Перевозки со штрафом за неудовлетворённый спрос · Холодков Антон Евгеньевич · Б24-517 · вариант 10

Установите зависимости по [инструкции в корне](../README.md#воспроизведение). Запустите расчёт в активном окружении из корня репозитория.

```sh
python -m lab02.run
```

Команда пересчитывает перевозки, проверки, жадную эвристику, схему сети и расширения. Для регенерации входа выполните `python -m lab02.run --generate`.

| Материал | Файлы |
| --- | --- |
| Постановка, анализ потоков и дефицита | [Отчёт](REPORT.md) |
| Узлы, маршруты, ёмкости, тарифы и штрафы | [Данные варианта](data/variant.json) |
| ЛП, проверка и эвристика | [transport.py](transport.py) · [run.py](run.py) · [figures.py](figures.py) |
| Потоки и сетевые балансы | [Дуги](results/solution.csv) · [Вершины](results/node_balances.csv) · [Обслуживание магазинов](results/store_service.csv) |
| Сценарии и графика | [Сценарии](results/scenarios.csv) · [Проверка](results/verification.csv) · [Жадный план](results/greedy.csv) · [Схема сети](results/network.png) |
| Логи HiGHS | [Базовый](results/base.log) · [Отказ](results/arc_failure.log) · [Рост спроса](results/demand_120.log) · [Перегрузка](results/arc_congestion.log) · [Без дефицита](results/strict_service.log) |
| Двойственная модель и расширения | [Пояснения](extras/STARRED.md) · [Код](extras.py) · [Результаты](results/extras/) |
