"""Checks the command line defaults and basic options."""
import unittest
import sys
from types import ModuleType
from unittest.mock import Mock, patch

import main
from main import makeSettings, parseArgs, settingsFromArgs


class CommandLineTests(unittest.TestCase):
    def test_default_settings(self):
        settings = makeSettings(500)

        self.assertEqual(settings["groupSpread"], 33)
        self.assertEqual(settings["leash"], 15)
        self.assertEqual(settings["correctionStrength"], 0.03)
        self.assertEqual(settings["correctionDuration"], 50)
        self.assertEqual(settings["correctionRadius"], 4)

    def test_command_line_options_are_read(self):
        args = parseArgs([
            "rumour", "--n=200", "--steps=10", "--headless", "--parallel"
        ])

        self.assertEqual(args.rumour, "rumour")
        self.assertEqual(args.n, 200)
        self.assertEqual(args.steps, 10)
        self.assertTrue(args.headless)
        self.assertTrue(args.parallel)

    def test_settings_from_arguments_match_defaults(self):
        self.assertEqual(settingsFromArgs(parseArgs([])), makeSettings(500))

    def test_parallel_option_reaches_the_live_viewer(self):
        viewer = ModuleType("viewer")
        viewer.runViewer = Mock(return_value=([], []))

        with patch.dict(sys.modules, {"viewer": viewer}):
            with patch.object(main, "showResults"):
                main.main(["rumour", "--steps=1", "--parallel"])

        self.assertTrue(viewer.runViewer.call_args.kwargs["parallel"])

    def test_population_must_be_positive(self):
        with self.assertRaises(ValueError):
            makeSettings(0)


if __name__ == "__main__":
    unittest.main()
