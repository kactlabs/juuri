from juuri.cli import main

from conftest import FakeLLM, triple


def saved(store, tmp_path):
    store.ingest("text", FakeLLM([triple("Reds", "PLAYS_FOR", "Ann", "Team", "Person")]))
    path = tmp_path / "g.json"
    store.save(path)
    return str(path)


def test_quarantine_lists_entries(store, tmp_path, capsys):
    path = saved(store, tmp_path)
    assert main(["quarantine", path]) == 0
    assert "domain" in capsys.readouterr().out


def test_discard_saves_back(store, tmp_path):
    from juuri import TripleStore
    path = saved(store, tmp_path)
    qid = TripleStore.load(path).quarantined()[0].id
    assert main(["discard", path, str(qid)]) == 0
    assert TripleStore.load(path).quarantined() == []


def test_missing_file_is_an_error(tmp_path, capsys):
    assert main(["quarantine", str(tmp_path / "nope.json")]) != 0
