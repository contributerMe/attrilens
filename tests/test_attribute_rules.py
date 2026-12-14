import unittest

from attrilens.attribute_rules import fields_for, field_choices


class AttributeRuleTests(unittest.TestCase):
    def test_refrigerator_color_is_experimental_and_other_fields_are_manual(self):
        fields = fields_for('refrigerator')
        self.assertEqual([f.key for f in fields], ['color', 'finish', 'doors', 'dispenser'])
        self.assertTrue(field_choices(fields[0], {'color': ['white']})[1])
        self.assertTrue(fields[0].experimental)
        self.assertTrue(all(f.model_head is None for f in fields[1:]))

    def test_clothing_uses_supported_suggestions_first(self):
        color = fields_for('shirt')[0]
        options, supported = field_choices(color, {'color': ['blue', 'black']})
        self.assertTrue(supported)
        self.assertEqual(options[:2], ['blue', 'black'])
        self.assertEqual(options.count('blue'), 1)
        neckline = next(f for f in fields_for('shirt') if f.key == 'neckline')
        self.assertEqual(field_choices(neckline, {'neckline': ['v-neck']})[0][0], 'v-neck')
        self.assertTrue(neckline.experimental)

    def test_range_and_unknown_types_do_not_invent_model_outputs(self):
        self.assertIn('cooktop', [f.key for f in fields_for('range / stove')])
        self.assertTrue(all(f.model_head is None for f in fields_for('range / stove')))
        self.assertEqual([f.key for f in fields_for('spoon')], ['color'])
        self.assertEqual(fields_for(None), ())


if __name__ == '__main__':
    unittest.main()
