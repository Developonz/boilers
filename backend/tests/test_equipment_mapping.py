"""Preserve the supplied OPC-to-equipment mapping through the dashboard overlay."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ml_service.dashboard.equipment import EquipmentMapping, equipment_line, unique_equipment


class EquipmentMappingTests(unittest.TestCase):
    def test_original_csv_lookup_and_episode_equipment_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'Связи_элементов_OPC_mapping.csv'
            pd.DataFrame([
                {'Наименование OPC-показателя': 'Ток двигателя ДВ-А', 'Оборудование / элемент': 'ДВ-А', 'Код оборудования': 'DV-A'},
                {'Наименование OPC-показателя': 'Ток двигателя ДВ-А', 'Оборудование / элемент': 'ДВ-А', 'Код оборудования': 'DV-A'},
                {'Наименование OPC-показателя': 'Ток двигателя ДВ-А', 'Оборудование / элемент': 'Электродвигатель А', 'Код оборудования': 'M-A'},
            ]).to_csv(path, index=False, encoding='utf-8-sig')
            mapping = EquipmentMapping(path)
            equipment = mapping.lookup('КА-5 ТОК ДВИГАТЕЛЯ ДВ-А', 'КА-5')
            self.assertEqual([e['code'] for e in equipment], ['DV-A', 'M-A'])
            self.assertEqual(mapping.lookup('Неизвестный датчик'), [])
            self.assertEqual(unique_equipment([{'equipment': equipment}, {'equipment': equipment}]), equipment)
            self.assertIn('ДВ-А (DV-A)', equipment_line(equipment))


if __name__ == '__main__':
    unittest.main()
