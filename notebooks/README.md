# Ноутбуки Classical ML Lab

В папке 30 ноутбуков — по одному на задачу — и `00_index.ipynb` с оглавлением.

## Запуск

```bash
cd /mnt/c/work/learning_ml
bash notebooks/run.sh
```

Открыть:

```text
http://127.0.0.1:8890/lab
```

Порт `8890` выбран потому, что `8888` на этой машине уже занят другим
JupyterLab. При необходимости порт можно изменить:

```bash
ML_JUPYTER_PORT=8891 bash notebooks/run.sh
```

В JupyterLab выберите ядро **Python (learning_ml)**.

С рабочего стола можно запускать `Classical ML Lab - Jupyter.bat`; он поднимает
этот же JupyterLab и открывает браузер. Остановка — `Classical ML Lab - Остановка.bat`
(она останавливает и портал, и Jupyter).

## Как устроен ноутбук

1. теория;
2. условие;
3. загрузка данных;
4. пустая ячейка «Твоя попытка»;
5. подсказки под раскрывающимися блоками;
6. reference-решение;
7. критерии приёмки.

Reference-код вынесен в отдельную ячейку. Сначала попробуйте сами, потом
запускайте `main()`.

## Проверка без Jupyter

```bash
# одно решение
.venv/bin/python solutions/m1_t01_accuracy_trap.py

# все решения модуля
.venv/bin/python verify.py --only m1

# все 30 решений
.venv/bin/python verify.py --jobs 4
```

## Пересобрать ноутбуки

Если поправили теорию/условие в `content/`:

```bash
.venv/bin/python notebooks/make_notebooks.py
```

Генератор создаёт `.ipynb` заново из `content/m1.py … m4.py`.
