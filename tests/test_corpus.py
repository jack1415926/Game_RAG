import unittest

from game_rag.corpus import Corpus, make_chunks


class ChunkTests(unittest.TestCase):
    def test_original_experiment_is_reproducible(self):
        corpus = Corpus()
        children = make_chunks(corpus)
        self.assertEqual((len(corpus.scenes), len(children), len(corpus.lines)), (4, 17, 44))
        self.assertEqual(sum(c["token_count"] for c in children), 3736)
        self.assertEqual([c["token_count"] for c in children], [
            232, 193, 234, 186, 248, 219, 187, 231, 206, 213, 229, 242, 210, 252, 241, 207, 206,
        ])
        for sid, scene in corpus.scenes.items():
            recovered, last_dialogue = [], []
            for chunk in (c for c in children if c["parent_scene_id"] == sid):
                self.assertEqual(chunk["overlap_line_ids"], last_dialogue)
                for lid in chunk["original_line_ids"]:
                    line_scene, line = corpus.lines[lid]
                    self.assertEqual(line_scene, sid)
                    recovered.append(line)
                    if line["line_type"] == "dialogue":
                        last_dialogue = [lid]
            self.assertEqual(recovered, scene["dialogues"])


if __name__ == "__main__":
    unittest.main()
