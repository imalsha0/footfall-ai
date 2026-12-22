"""Pure crossing-counter edge tests (standard-library unittest)."""

import unittest

from app.vision.counter import CountingLine, Direction, LineCounter


class LineCounterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = LineCounter(CountingLine((0.0, 0.0), (10.0, 0.0), deadband=1.0, positive_to_negative_is_in=False))

    def update(self, frame: int, tracks: dict[int, tuple[float, float]]):
        return self.counter.update(frame, frame / 10, tracks)

    def test_counts_completed_crossing_once_at_confirmation_time(self) -> None:
        self.update(0, {1: (5, -3)})
        self.assertEqual(self.update(1, {1: (5, -0.5)}), ())
        events = self.update(2, {1: (5, 3)})
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0].direction, events[0].frame_index, events[0].timestamp_seconds), (Direction.IN, 2, 0.2))
        self.assertEqual((self.counter.in_count, self.counter.out_count), (1, 0))
        self.assertEqual(self.update(3, {1: (5, 2)}), ())

    def test_return_before_opposite_deadband_does_not_count(self) -> None:
        self.update(0, {1: (5, -3)})
        self.update(1, {1: (5, 0.2)})
        self.assertEqual(self.update(2, {1: (5, -3)}), ())
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 0))

    def test_direct_fast_jump_counts_and_reverse_is_a_new_event(self) -> None:
        self.update(0, {1: (5, -4)})
        first = self.update(1, {1: (5, 4)})
        second = self.update(2, {1: (5, -4)})
        self.assertEqual([first[0].direction, second[0].direction], [Direction.IN, Direction.OUT])
        self.assertEqual((self.counter.in_count, self.counter.out_count), (1, 1))

    def test_same_direction_cooldown_suppresses_repeats_but_allows_reverse(self) -> None:
        counter = LineCounter(
            CountingLine((0, 0), (10, 0), 1, positive_to_negative_is_in=False),
            same_direction_cooldown_seconds=1.0,
        )
        counter.update(0, 0.0, {1: (5, -3)})
        first_in = counter.update(1, 0.1, {1: (5, 3)})
        first_out = counter.update(2, 0.2, {1: (5, -3)})
        repeated_in = counter.update(3, 0.3, {1: (5, 3)})
        later_out = counter.update(13, 1.3, {1: (5, -3)})

        self.assertEqual(first_in[0].direction, Direction.IN)
        self.assertEqual(first_out[0].direction, Direction.OUT)
        self.assertEqual(repeated_in, ())
        self.assertEqual(later_out[0].direction, Direction.OUT)
        self.assertEqual((counter.in_count, counter.out_count), (1, 2))

    def test_same_direction_cooldown_is_cleared_by_reset(self) -> None:
        counter = LineCounter(
            CountingLine((0, 0), (10, 0), 1, positive_to_negative_is_in=False),
            same_direction_cooldown_seconds=10.0,
        )
        counter.update(0, 0.0, {1: (5, -3)})
        self.assertEqual(counter.update(1, 0.1, {1: (5, 3)})[0].direction, Direction.IN)
        counter.reset()
        counter.update(0, 0.0, {1: (5, -3)})
        self.assertEqual(counter.update(1, 0.1, {1: (5, 3)})[0].direction, Direction.IN)

    def test_crossing_outside_finite_endpoints_is_ignored(self) -> None:
        self.update(0, {1: (14, -3)})
        self.assertEqual(self.update(1, {1: (14, 3)}), ())
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 0))

    def test_exact_endpoint_is_included(self) -> None:
        self.update(0, {1: (0, -3)})
        self.assertEqual(len(self.update(1, {1: (0, 3)})), 1)

    def test_simultaneous_opposite_crossings_are_independent(self) -> None:
        self.update(0, {1: (3, -3), 2: (7, 3)})
        events = self.update(1, {1: (3, 3), 2: (7, -3)})
        self.assertEqual({event.direction for event in events}, {Direction.IN, Direction.OUT})
        self.assertEqual((self.counter.in_count, self.counter.out_count), (1, 1))

    def test_short_gap_preserves_state_and_long_gap_reinitializes(self) -> None:
        self.update(0, {1: (5, -3)})
        self.update(3, {1: (5, -3)})
        self.assertEqual(len(self.update(4, {1: (5, 3)})), 1)

        fresh = LineCounter(self.counter.line, max_gap_frames=2)
        fresh.update(0, 0, {9: (5, -3)})
        self.assertEqual(fresh.update(4, 0.4, {9: (5, 3)}), ())
        self.assertEqual((fresh.in_count, fresh.out_count), (0, 0))

    def test_new_track_on_far_side_does_not_count(self) -> None:
        self.assertEqual(self.update(0, {1: (5, 3)}), ())
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 0))

    def test_reset_clears_counts_tracks_and_timeline(self) -> None:
        self.update(0, {1: (5, -3)})
        self.update(1, {1: (5, 3)})
        self.counter.reset()
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 0))
        self.assertEqual(self.counter.update(0, 0, {1: (5, 3)}), ())

    def test_degenerate_line_and_invalid_frame_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CountingLine((1, 1), (1, 1), deadband=1)
        self.update(0, {})
        with self.assertRaises(ValueError):
            self.update(0, {})


    def test_hover_and_jitter_in_deadband_do_not_repeat_events(self) -> None:
        self.update(0, {1: (5, -3)})
        self.assertEqual(self.update(1, {1: (5, -1)}), ())
        self.assertEqual(self.update(2, {1: (5, 0.4)}), ())
        self.assertEqual(self.update(3, {1: (5, -0.2)}), ())
        self.assertEqual(self.update(4, {1: (5, 1)}), ())
        events = self.update(5, {1: (5, 1.01)})
        self.assertEqual(len(events), 1)
        self.assertEqual((self.counter.in_count, self.counter.out_count), (1, 0))

    def test_direction_can_be_reversed_by_configuration(self) -> None:
        reverse = LineCounter(CountingLine((0, 0), (10, 0), 1, positive_to_negative_is_in=True))
        reverse.update(0, 0, {1: (5, -3)})
        self.assertEqual(reverse.update(1, 0.1, {1: (5, 3)})[0].direction, Direction.OUT)
        reverse.update(2, 0.2, {1: (5, -3)})
        self.assertEqual((reverse.in_count, reverse.out_count), (1, 1))

    def test_smaller_deadband_reduces_synthetic_confirmation_latency_but_increases_jitter_sensitivity(self) -> None:
        slow = LineCounter(CountingLine((0, 0), (100, 0), 12, positive_to_negative_is_in=False))
        fast = LineCounter(CountingLine((0, 0), (100, 0), 6, positive_to_negative_is_in=False))
        positions = [-20, -10, 0, 10, 13]
        slow_events = []
        fast_events = []
        for frame, y in enumerate(positions):
            slow_events.extend(slow.update(frame, frame / 10, {1: (50, y)}))
            fast_events.extend(fast.update(frame, frame / 10, {1: (50, y)}))
        self.assertEqual(fast_events[0].frame_index, 3)
        self.assertEqual(slow_events[0].frame_index, 4)
        self.assertAlmostEqual(slow_events[0].timestamp_seconds - fast_events[0].timestamp_seconds, 0.1)

        jitter_six = LineCounter(CountingLine((0, 0), (100, 0), 6, positive_to_negative_is_in=False))
        jitter_twelve = LineCounter(CountingLine((0, 0), (100, 0), 12, positive_to_negative_is_in=False))
        jitter_events = []
        for frame, y in enumerate([-20, 0, 7, 0, -7]):
            jitter_events.extend(jitter_six.update(frame, frame / 10, {1: (50, y)}))
            jitter_twelve.update(frame, frame / 10, {1: (50, y)})
        self.assertEqual([event.direction for event in jitter_events], [Direction.IN, Direction.OUT])
        self.assertEqual((jitter_twelve.in_count, jitter_twelve.out_count), (0, 0))



if __name__ == "__main__":
    unittest.main()
