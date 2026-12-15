"""Build little-endian uint16 tables in activation-major order from RTL."""
import argparse
import hashlib
from array import array
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RTL = ROOT.parent / "rtl" / "approx8"
SIM_SOURCES = tuple(Path(name) for name in (
    "unisims/LUT6.v", "unisims/LUT6_2.v", "unisims/CARRY4.v", "glbl.v"
))

BENCH = """`timescale 1ns/1ps
module table_tb;
  reg [7:0] a, b;
  wire [15:0] hp, lp;
  integer i, j;
  top_multiplier8_hp h(a,b,hp);
  top_multiplier8_lp l(a,b,lp);
  initial begin
    for (i=0; i<256; i=i+1) begin
      for (j=0; j<256; j=j+1) begin
        a=i; b=j;
        #1 $display("%0d %0d %0d %0d", i, j, hp, lp);
      end
    end
  end
endmodule
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(directory):
    directory.mkdir(parents=True, exist_ok=True)
    sources = [path for mode in ("hp", "lp") for path in sorted((RTL / mode).glob("*.v"))]
    if len(sources) != 8:
        raise ValueError(f"Incomplete RTL file list under {RTL}")

    provenance = {str(path.relative_to(ROOT.parent)): digest(path) for path in sources}
    provenance["generator"] = digest(Path(__file__))
    vivado = os.environ.get("XILINX_VIVADO")
    if not vivado:
        vivado_bin = shutil.which("vivado")
        if vivado_bin:
            vivado = Path(vivado_bin).resolve().parents[1]
    simulation = [Path(vivado) / "data/verilog/src" / path for path in SIM_SOURCES] if vivado else []
    have_simulation = bool(simulation) and all(path.is_file() for path in simulation)
    if have_simulation:
        provenance.update({path.name: digest(path) for path in simulation})

    manifest = directory / "manifest.json"
    tables = ["hp.bin", "lp.bin", "exact.txt"]
    if manifest.exists():
        old = json.loads(manifest.read_text())
        expected_sources = provenance.keys() | {path.name for path in SIM_SOURCES}
        if old["sources"].keys() == expected_sources and all(
            old["sources"][name] == checksum for name, checksum in provenance.items()
        ) and all(
            (directory / name).is_file() and old["tables"].get(name) == digest(directory / name)
            for name in tables
        ):
            return old

    if not have_simulation:
        raise RuntimeError("No matching APESM tables. Copy build/lut from a run with matching sources "
                           "or set XILINX_VIVADO and regenerate with Icarus Verilog.")
    bench = directory / "table_tb.sv"
    bench.write_text(BENCH)
    executable = directory / "table.vvp"
    subprocess.run(["iverilog", "-g2012", "-s", "table_tb", "-s", "glbl", "-o", str(executable),
                    str(bench), *map(str, [*sources, *simulation])], check=True)
    rows = subprocess.check_output(["vvp", str(executable)], text=True).splitlines()
    if len(rows) != 65536:
        raise ValueError(f"RTL produced {len(rows)} rows, expected 65536")
    hp, lp = array("H"), array("H")
    for index, row in enumerate(rows):
        a, b, h, l = map(int, row.split())
        if (a, b) != divmod(index, 256):
            raise ValueError(f"Out-of-order RTL row {index}: {row}")
        hp.append(h)
        lp.append(l)
    for name, table in (("hp.bin", hp), ("lp.bin", lp)):
        if sys.byteorder == "big":
            table.byteswap()
        (directory / name).write_bytes(table.tobytes())
    (directory / "exact.txt").write_text(
        "".join(" ".join(str(a * b) for b in range(256)) + "\n" for a in range(256))
    )
    info = {"entries": 65536, "index": "256 * activation + weight",
            "sources": provenance, "tables": {name: digest(directory / name) for name in tables}}
    manifest.write_text(json.dumps(info, indent=2) + "\n")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "build" / "lut")
    print(json.dumps(build(parser.parse_args().directory), indent=2))
