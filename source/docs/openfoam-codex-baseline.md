# Aero2D + OpenFOAM v2312: база для разработки

Исходники соответствуют набору Aero2D_OpenFOAM_Selector_Offline_Win64 +
Aero2D_OpenFOAM_SA_RC_Win64_Update + Aero2D_SA-RC_Launch_Fix.
Последний патч исправляет проверку окна после переноса кнопок импорта и
экспорта сетки. Офлайн-установщики Python, OpenFOAM и MPI в эту ветку не входят.

Для разработки: `python -m pip install -e ".[test,rans]"`, затем
`python -m aero2d.gui`. Режим «RANS — OpenFOAM» использует отдельно
установленный OpenFOAM v2312. Для первого прогона выберите SST: эта модель
не требует дополнительного плагина. Windows-библиотека SA-RC и её исходники
находятся в `aero2d/openfoam_plugins` и `third_party/openfoam` соответственно.

Для этапа 3D см. [синтетическое полукрыло](../benchmarks/openfoam_halfwing/README.md).
Это отдельный эталонный кейс для проверки прохождения цепочки, не готовый
3D-режим Aero2D. Основной интерфейс и нативный решатель остаются 2D.
