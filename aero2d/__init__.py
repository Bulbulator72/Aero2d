"""aero2d — расчёт аэродинамических характеристик двумерных профилей."""
import os as _os

# без служебных сообщений XLA («Constant folding an instruction is taking > 1s» — это
# компиляция при первой итерации, на результат не влияет): переменная должна быть задана
# до первого импорта jax, поэтому — здесь, при импорте пакета
_os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# версия — дата сборки; показывается в заголовке окна и в aero2d.exe --selftest
__version__ = "2026.12.21-wing-flap17-controls1"
