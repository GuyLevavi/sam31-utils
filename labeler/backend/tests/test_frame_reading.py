"""label_ui_kit v14: pictures for the page are read ahead into RAM, within the limit."""
import random
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.services import video_source


class FrameReadingTests(unittest.TestCase):
    def open(self, count, limit=10 ** 9, pace=0.0):
        """A clip whose frame n is the text n, 100 bytes long."""
        decoded = []
        lock = threading.Lock()

        def encode(_decoder, index):
            time.sleep(pace)
            with lock:
                decoded.append(index)
            return str(index).encode().ljust(100)
        for item in (patch.object(video_source, 'open_decoder', lambda _path: SimpleNamespace(metadata=SimpleNamespace(num_frames=count))),
                     patch.object(video_source._Clip, '_encode', staticmethod(encode)), patch.object(video_source, 'CACHE_BYTES', limit)):
            item.start()
            self.addCleanup(item.stop)
        clip = video_source._Clip('clip.mp4')
        self.addCleanup(video_source._clips.clear)
        video_source._clips['clip.mp4'] = clip
        self.addCleanup(clip.close)
        return clip, decoded

    def settle(self, clip):
        end = time.monotonic() + 10
        while clip.worker is not None and time.monotonic() < end:
            time.sleep(0.005)
        self.assertIsNone(clip.worker)

    def test_the_whole_clip_is_read_once(self):
        clip, decoded = self.open(300)
        self.assertEqual(clip.jpeg(120).strip(), b'120')
        self.settle(clip)
        self.assertEqual(sorted(decoded), list(range(300)))
        self.assertEqual([clip.jpeg(i).strip() for i in range(300)], [str(i).encode() for i in range(300)])
        self.assertEqual(len(decoded), 300)

    def test_the_limit_holds_and_reading_comes_to_rest(self):
        clip, _ = self.open(1000, limit=100 * 100)
        rng = random.Random(1)
        for index in [0, 999, 500, *(rng.randrange(1000) for _ in range(30))]:
            self.assertEqual(clip.jpeg(index).strip(), str(index).encode())
            self.settle(clip)
            self.assertLessEqual(clip.bytes, 100 * 100)
            self.assertEqual(clip.bytes, 100 * len(clip.cache))
            for near in range(index, min(1000, index + 20)):
                self.assertIn(near, clip.cache)

    def test_many_requests_at_once_get_their_own_frame(self):
        clip, _ = self.open(400, pace=0.0005)
        wrong = []

        def ask(seed):
            rng = random.Random(seed)
            for _ in range(60):
                index = rng.randrange(400)
                if clip.jpeg(index).strip() != str(index).encode():
                    wrong.append(index)
        threads = [threading.Thread(target=ask, args=(seed,)) for seed in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(wrong, [])
        self.assertRaises(IndexError, clip.jpeg, 400)

    def test_closing_stops_the_reading(self):
        clip, decoded = self.open(100000, pace=0.0005)
        clip.jpeg(0)
        time.sleep(0.05)
        clip.close()
        self.settle(clip)
        self.assertEqual((len(clip.cache), clip.bytes), (0, 0))


if __name__ == '__main__':
    unittest.main()
