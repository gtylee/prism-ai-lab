import unittest
from prism.pythia import cases, candidate_ids


class FakeTokenizer:
    def encode(self, s, add_special_tokens=False):
        return [1, 2] + ([100+int(s[-1])] if s[-1].isdigit() else [])


class ProtocolTest(unittest.TestCase):
    def test_cases(self):
        rows = list(cases())
        self.assertEqual(len(rows), 165)
        self.assertTrue(all(0 <= a+b <= 9 for a,b,_,_ in rows))
        self.assertEqual(len({(a,b,v) for a,b,v,_ in rows}), len(rows))

    def test_candidate_single_token(self):
        base, ids = candidate_ids(FakeTokenizer(), "2 + 3 =")
        self.assertEqual(base, [1, 2])
        self.assertEqual(ids, list(range(100,110)))

    def test_boundary_rejection(self):
        class Bad:
            def encode(self,s,add_special_tokens=False):
                return [1,2,3,4] if s[-1].isdigit() else [1,2]
        with self.assertRaises(ValueError):
            candidate_ids(Bad(), "2 + 3 =")
