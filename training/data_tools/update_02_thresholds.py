"""Update notebook presentation, preserving its settings and existing outputs."""
from pathlib import Path
import sys
from update_02_related_correction import update as update_legacy


def update(path,library_root=None):
    if 'import detector_notebook_clean as DR' in Path(path).read_text(encoding='utf-8'):
        from update_02_clean import update as update_clean
        return update_clean(path,library_root)
    return update_legacy(path,library_root)

if __name__=='__main__':
    training=Path(__file__).resolve().parents[1]
    target=Path(sys.argv[1]) if len(sys.argv)>1 else training/'02_Обучение.ipynb'
    backup=update(target,training/'lib')
    print('Обновлены отчёты порогов 02; SETTINGS и пути сохранены: '+str(target))
    if backup:print('Копия прежнего ноутбука: '+str(backup))
