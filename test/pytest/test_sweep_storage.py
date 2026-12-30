import pytest

from labcore.measurement.storage import run_and_save_sweep


@pytest.mark.parametrize(
    "name", ["a/b", "a\\b", "a:b", "a.b", "a,b", "a\nb", "a\x00b", "a "]
)
def test_invalid_sweep_name_does_not_create_files(short_sweep, tmp_path, name):
    with pytest.raises(ValueError, match="sweep name"):
        run_and_save_sweep(short_sweep, str(tmp_path), name)
    assert not list(tmp_path.iterdir())


def test_valid_sweep_name_is_preserved(short_sweep, tmp_path):
    name = "sweep 01_Δ-2"
    path, _ = run_and_save_sweep(short_sweep, str(tmp_path), name)
    assert name in str(path)
