"""Preserve the supplied OPC-to-equipment mapping through the dashboard overlay."""
import ast
from pathlib import Path
import re
import tempfile
import unittest

import pandas as pd


class EquipmentMappingTests(unittest.TestCase):
    def test_original_csv_lookup_and_episode_equipment_are_preserved(self):
        source = ast.parse((Path(__file__).parent / 'main.py').read_text(encoding='utf-8'))
        names = {'_norm_key', '_load_opc_equipment', 'equipment_of', 'equipment_line', 'display_name', 'unique_equipment'}
        nodes = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in names]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'Связи_элементов_OPC_mapping.csv'
            pd.DataFrame([
                {'Наименование OPC-показателя': 'Ток двигателя ДВ-А', 'Оборудование / элемент': 'ДВ-А', 'Код оборудования': 'DV-A'},
                {'Наименование OPC-показателя': 'Ток двигателя ДВ-А', 'Оборудование / элемент': 'ДВ-А', 'Код оборудования': 'DV-A'},
                {'Наименование OPC-показателя': 'Ток двигателя ДВ-А', 'Оборудование / элемент': 'Электродвигатель А', 'Код оборудования': 'M-A'},
            ]).to_csv(path, index=False, encoding='utf-8-sig')
            scope = dict(pd=pd, re=re, OPC_MAPPING_FILE=path, _OPC_EQUIPMENT={})
            program = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
            exec(compile(ast.fix_missing_locations(program), 'equipment_mapping', 'exec'), scope)
            scope['_load_opc_equipment']()
            equipment = scope['equipment_of']('КА-5 ТОК ДВИГАТЕЛЯ ДВ-А', 'КА-5')
            self.assertEqual([e['code'] for e in equipment], ['DV-A', 'M-A'])
            self.assertEqual(scope['equipment_of']('Неизвестный датчик'), [])
            self.assertEqual(scope['unique_equipment']([{'equipment': equipment}, {'equipment': equipment}]), equipment)
            self.assertIn('ДВ-А (DV-A)', scope['equipment_line'](equipment))


if __name__ == '__main__':
    unittest.main()
