"""Try the frozen rollback prompt once with the same guidance moved to another slot."""
from dataclasses import replace

from backend.config import FIXTURES_DIR, RUNTIME_DIR
from backend.flight_recorder import load_fixture
from backend.memory_debugger.isolator import run_memory_debugger, save_memory_report
from backend.memory_debugger.rollback import ROLLBACK_MEMORIES


def rotated_catalog():
    notes = ROLLBACK_MEMORIES[5:] + ROLLBACK_MEMORIES[:5]
    return [replace(note, id=slot.id, is_obsolete_seed=False)
            for slot, note in zip(ROLLBACK_MEMORIES, notes, strict=True)]


if __name__ == "__main__":
    report = run_memory_debugger(
        scenario_id="rollback",
        fixture=load_fixture(FIXTURES_DIR / "webhook_v3_live.replay.json"),
        memories_pool=rotated_catalog(),
        search_strategy="ddmin",
        base_seed=201,
        control_repetitions=5,
        trial_budget=48,
        cache_file=None,
    )
    path = save_memory_report(report, path=RUNTIME_DIR / "rollback_rotated.json")
    print(path.name, report.status, report.suspect_ids, report.summary)
