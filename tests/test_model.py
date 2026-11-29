"""Simple checks for the agent and rumour rules."""
import math
import unittest

from agent import Agent, UNAWARE, SPREADER, CORRECTOR, STIFLER
from simulation import makeAgents, pickSubject, rollSpread, runSimulation
import main


class ModelTests(unittest.TestCase):
    def new_agent(self, state=UNAWARE):
        return Agent(50, 50, state, gullibility=1, group=0)

    def test_loyal_friend_stays_friends_after_hearing_rumour(self):
        friend = self.new_agent()
        friend.isFriend = True
        friend.wasFriend = True
        friend.loyalty = 1

        friend.becomeSpreader(time=3)

        self.assertTrue(friend.isFriend)
        self.assertFalse(friend.avoiding)

    def test_unloyal_friend_becomes_a_former_friend(self):
        friend = self.new_agent()
        friend.isFriend = True
        friend.wasFriend = True
        friend.linger = True
        friend.loyalty = 0

        friend.becomeSpreader(time=5)

        self.assertFalse(friend.isFriend)
        self.assertTrue(friend.wasFriend)
        self.assertFalse(friend.linger)
        self.assertTrue(friend.avoiding)
        self.assertEqual(friend.friendshipEndedAt, 5)

    def test_correction_stops_avoidance_but_does_not_restore_friendship(self):
        friend = self.new_agent()
        friend.isFriend = True
        friend.wasFriend = True
        friend.loyalty = 0
        friend.becomeSpreader()

        friend.becomeCorrector()

        self.assertFalse(friend.believed)
        self.assertFalse(friend.avoiding)
        self.assertFalse(friend.isFriend)
        self.assertTrue(friend.wasFriend)

    def test_silent_believer_believes_but_does_not_spread(self):
        person = self.new_agent()

        person.becomeSilentBeliever(source=2, generation=1, time=4)

        self.assertEqual(person.state, STIFLER)
        self.assertTrue(person.believed)
        self.assertFalse(person.ignored)

    def test_sharing_tendency_decides_whether_believer_spreads(self):
        source = self.new_agent(SPREADER)
        source.becomeSpreader()

        silent = self.new_agent()
        silent.x = 51
        silent.sharingTendency = 0

        spreader = self.new_agent()
        spreader.x = 51
        spreader.sharingTendency = 1

        rollSpread(
            [source, silent, spreader],
            time=1,
            contactRadius=4,
            rumourStrength=1,
            correctionStrength=0,
            minInterest=0,
        )

        self.assertEqual(silent.state, STIFLER)
        self.assertTrue(silent.believed)
        self.assertEqual(spreader.state, SPREADER)

    def test_corrector_can_change_a_spreader(self):
        corrector = self.new_agent(CORRECTOR)
        corrector.becomeCorrector()

        believer = self.new_agent(SPREADER)
        believer.x = 51
        believer.openness = 1
        believer.becomeSpreader()

        rollSpread(
            [corrector, believer],
            time=1,
            contactRadius=4,
            rumourStrength=0,
            correctionStrength=1,
        )

        self.assertEqual(believer.state, CORRECTOR)
        self.assertFalse(believer.believed)

    def test_corrector_stops_after_its_timer_runs_out(self):
        person = self.new_agent()
        person.correctionDuration = 2
        person.becomeCorrector()

        person.tick()
        self.assertEqual(person.state, CORRECTOR)

        person.tick()
        self.assertEqual(person.state, STIFLER)

    def test_friends_start_within_the_friend_radius(self):
        agents = makeAgents(80, seed=42, noGroupFraction=0.2, leash=15)
        original_groups = [agent.group for agent in agents]

        pickSubject(
            agents,
            group=3,
            friendCount=10,
            lingerCount=3,
            friendRadius=4,
        )

        subject = next(agent for agent in agents if agent.isSubject)
        friends = [agent for agent in agents if agent.wasFriend]
        close_friends = [agent for agent in friends if agent.linger]

        self.assertEqual([agent.group for agent in agents], original_groups)
        self.assertEqual(len(friends), 10)
        self.assertEqual(len(close_friends), 3)
        for friend in close_friends:
            distance = math.dist((friend.x, friend.y), (subject.x, subject.y))
            self.assertLessEqual(distance, 4 + 1e-9)

    def test_population_count_stays_the_same_during_a_run(self):
        settings = main.makeSettings(40)
        agents = main.buildAgents(40, seed=42, settings=settings)

        counts, _, _ = runSimulation(agents, steps=10, settings=settings)

        for row in counts:
            self.assertEqual(sum(row), 40)


if __name__ == "__main__":
    unittest.main()
