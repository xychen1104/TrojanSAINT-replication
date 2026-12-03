import tempfile
import unittest
from pathlib import Path

from trojansaint.netlist import featurize, parse_netlist


class PipelineTest(unittest.TestCase):
    def test_tiny_netlist(self):
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / "tiny.v"
            sample.write_text(
                "module tiny(a,b,y); input a,b; output y; wire n;\n"
                "AND2X1 U1 (.A(a), .B(b), .Y(n));\n"
                "INVX1 TrojanU2 (.A(n), .Y(y)); endmodule\n",
                encoding="utf-8",
            )
            graph, _ = parse_netlist(sample)
            featurize([graph])
            self.assertEqual(len(graph.instances), 2)
            self.assertEqual(graph.labels.tolist(), [0, 1])
            self.assertEqual(graph.adjacency[0].tolist(), [1])
            self.assertEqual(graph.features.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
