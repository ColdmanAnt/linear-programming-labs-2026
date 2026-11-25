# Лабораторная работа № 3

Минимальный ассортимент магазина · Холодков Антон Евгеньевич · Б24-517 · вариант 10

Установите зависимости по [инструкции в корне](../README.md#воспроизведение). Запустите расчёт в активном окружении из корня репозитория.

```sh
python -m lab03.run
```

Команда пересчитывает MILP, её ЛП-релаксацию, жадную эвристику и расширения. Для восстановления входа выполните `python -m lab03.run --generate`. Интерактивное окно лимита SKU открывается командой `python -m lab03.budget --interactive`.

| Материал | Файлы |
| --- | --- |
| Постановка и анализ | [Отчёт](REPORT.md) |
| 20 SKU и шесть категорий | [Данные варианта](data/variant.json) |
| Модель и проверка | [assortment.py](assortment.py) · [run.py](run.py) |
| Планы MILP, ЛП и эвристики | [Активированные SKU](results/solution.csv) · [Распределение объёмов](results/allocations.csv) · [Покрытие](results/coverage.csv) |
| Сценарии и сравнение | [Сценарии](results/scenarios.csv) · [Проверка](results/verification.csv) · [Эвристика](results/greedy.csv) · [График](results/assortment.png) |
| Логи HiGHS | [Базовая MILP](results/base_milp.log) · [Релаксация базовой](results/base_relaxation.log) · [Дефицитная MILP](results/shortage_milp.log) · [Стрессовая MILP](results/stress_milp.log) |
| Формулировки, масштаб, спрос и бюджет | [Пояснения](extras/STARRED.md) · [Код](extras.py) · [Лимит SKU](budget.py) · [Результаты](results/extras/) |
