import unittest
from src.demo import build_model,dataset
class TestDemo(unittest.TestCase):
 def test_fit_predict(self):
  x,y=zip(*dataset()); model=build_model().fit(x,y)
  self.assertEqual(model.predict(['account login help'])[0],'account_help')
 def test_unique_examples(self):
  x,y=zip(*dataset()); self.assertEqual(len(x),len(set(x)))
