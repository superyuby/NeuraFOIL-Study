"""NeuraFOIL study tests.

Tests run small pieces of the code and check the answer. If a later change breaks something, a
test fails and tells us.

- tests/unit: quick checks of a single function, often with numbers you can verify by hand.
- tests/integration: checks that several parts work together, such as a whole training run.

Run them all with: python -m unittest discover -s tests -v

Things you will see often:

- setUp runs before every test and prepares fresh data.
- self.assert... is the actual check. The test fails if it is not true.
- assertRaises(...) means "this must give an error". Many tests feed in bad data on purpose.
- subTest repeats the same check for several inputs and reports which one failed.
- patch replaces a function for a short time, for example to simulate a crash.
- tempfile.TemporaryDirectory gives an empty folder that is deleted at the end.
"""
