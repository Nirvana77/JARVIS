"""NLU pipeline: corpus build, training, thresholded classification, slots."""

from __future__ import annotations

import dataclasses

import pytest

from jarvis.nlu import slots
from jarvis.nlu.classifier import UNKNOWN, Classifier
from jarvis.nlu.corpus import build_corpus, expand_pattern, read_corpus_db, write_corpus_db
from jarvis.nlu.train import latest_version, train
from jarvis.skills.registry import BUILTIN_PACKAGE, Registry


# -- corpus -------------------------------------------------------------------

def test_expand_pattern_fills_placeholder():
    out = expand_pattern("Search {intent}")
    assert "Search black holes" in out
    assert all("{intent}" not in phrasing for phrasing in out)
    assert expand_pattern("Goodbye") == ["Goodbye"]


def test_build_corpus_from_seed_has_expected_labels():
    corpus = build_corpus()
    labels = {e.label for e in corpus}
    for expected in ("search", "open_app", "play", "note", "greeting", "goodbye", "shutdown"):
        assert expected in labels
    # placeholder expansion means the search class has many examples
    assert sum(1 for e in corpus if e.label == "search") >= 8


def test_meta_skill_intents_are_in_the_seed_corpus():
    labels = {e.label for e in build_corpus()}
    assert {"teach", "edit_skill", "revert_skill", "remove_skill"} <= labels


def test_corpus_sqlite_roundtrip(tmp_path):
    corpus = build_corpus()
    db = tmp_path / "corpus.sqlite"
    write_corpus_db(corpus, db)
    back = read_corpus_db(db)
    assert {(e.text, e.label) for e in back} == {(e.text, e.label) for e in corpus}


# -- slots ------------------------------------------------------------------

@pytest.mark.parametrize(
    "label,text,expected",
    [
        ("search", "search black holes", {"query": "black holes"}),
        ("search", "hey jarvis look up the speed of light", {"query": "the speed of light"}),
        ("search", "tell me about neptune please", {"query": "neptune"}),
        # Whisper hears "look up" as "look out" (2026-12-26, the Voice PE)
        ("search", "Look out the non-emergency number.", {"query": "the non-emergency number"}),
    ("search", "Look at the non-emergency number.", {"query": "the non-emergency number"}),
    ("search", "Look up at the non-emergency number in Sweden.", {"query": "the non-emergency number in Sweden"}),
        ("play", "play some lofi", {"query": "some lofi"}),
        ("open_app", "open github for me", {"app": "github"}),
        ("note", "note that the wifi code is 1234", {"text": "the wifi code is 1234"}),
        ("greeting", "are you awake jarvis", {}),
        ("goodbye", "go to sleep", {}),
    ],
)
def test_slot_extraction(label, text, expected):
    assert slots.extract(label, text) == expected


# -- train + classify -----------------------------------------------------------

@pytest.fixture(scope="module")
def trained(tmp_path_factory, embedder, embedding_model):
    out = tmp_path_factory.mktemp("nlu_model")
    corpus = build_corpus()
    result = train(corpus, embedding_model, out)
    assert result.version == 1
    assert latest_version(out) == 1
    clf = Classifier.load(out, embedding_model, threshold=0.35)
    return clf, out, result


def test_seed_intents_classify_above_threshold(trained):
    clf, _, _ = trained
    cases = {
        "search black holes": "search",
        "hey jarvis are you there": "greeting",
        "go to sleep": "goodbye",
        "shut yourself down": "shutdown",
        "play some jazz": "play",
        "open spotify": "open_app",
        "make a note that the meeting moved to friday": "note",
    }
    for text, expected in cases.items():
        label, conf = clf.predict(text)
        assert label == expected, f"{text!r} -> {label} ({conf:.2f})"
        assert conf >= clf.threshold


@pytest.fixture(scope="module")
def trained_with_builtins(tmp_path_factory, config, embedder, embedding_model):
    """What a real start trains on: the seed intents plus every builtin skill's
    own examples (`app.rebuild_nlu`). The data dir is a tmp one, so no edge
    tools or learned skills of this install are in it."""
    scratch = tmp_path_factory.mktemp("nlu_builtins")
    registry = Registry.discover(
        dataclasses.replace(config, data_dir=scratch), packages=(BUILTIN_PACKAGE,)
    )
    train(build_corpus(manifests=registry.manifests()), embedding_model, scratch / "model")
    return Classifier.load(scratch / "model", embedding_model, threshold=0.35)


def test_knowledge_intents_classify_and_leave_search_alone(trained_with_builtins):
    """M5. "Remember that ..." used to be a way to dictate a note; the PRD's
    knowledge base gives it to the `remember` skill. `recall` must take the
    questions about the user's own notes without taking the encyclopedia ones
    from `search`."""
    clf = trained_with_builtins
    cases = {
        "remember that i parked on level three": "remember",
        "remember the gate code is 7731": "remember",
        "what do my notes say about the wifi code": "recall",
        "where did i park": "recall",
        "what does the manual say about descaling": "recall",
        "what did i tell you about the dentist": "recall",
        "note that the wifi code is 1234": "note",
        "what is photosynthesis": "search",
        "who is ada lovelace": "search",
        "search black holes": "search",
    }
    for text, expected in cases.items():
        label, conf = clf.predict(text)
        assert label == expected, f"{text!r} -> {label} ({conf:.2f})"
        assert conf >= clf.threshold
    # the new intents' frames must not be so loose that junk lands in them
    for junk in ("asdf qwer zxcv", "blorp gnnn wibble frotz"):
        assert clf.predict(junk)[0] == UNKNOWN


def test_lights_take_the_home_assistant_requests(trained_with_builtins):
    """"Turn off all my home assistant lights" is the `lights` builtin, and a
    neighbour of it ("check the cluster", "what time is it") is not."""
    clf = trained_with_builtins
    for text in ("turn off all my home assistant lights", "turn off all the lights",
                 "switch the lights off", "lights off", "turn on the lights",
                 # 2026-12-21, said to the Voice PE
                 "Turn on Master bedroom light.", "What lights is there?",
                 "How many lights are there in my house?", "which lights are on",
                 "is the bedroom light on"):
        label, conf = clf.predict(text)
        assert label == "lights", f"{text!r} -> {label} ({conf:.2f})"
    for text, other in {"check the kubernetes status": "cluster_status",
                        "what time is it": "clock"}.items():
        assert clf.predict(text)[0] == other


def test_lights_take_the_brightness_requests(trained_with_builtins):
    """2026-12-30: "adjust the brightness of all the lights", and the ways it is said."""
    clf = trained_with_builtins
    for text in ("adjust the brightness of all the lights", "set all the lights to 50 percent",
                 "Set the brightness to 40%.", "dim the lights", "make the lights brighter",
                 "turn the lights down to 20 percent", "Dim the bedroom light to ten percent.",
                 "lower the brightness of the lights", "how bright are the lights"):
        label, conf = clf.predict(text)
        assert label == "lights", f"{text!r} -> {label} ({conf:.2f})"
    # neighbours in words, not in meaning
    for text, other in {"turn off the music": "music", "turn off my pc": "pc",
                        "what is photosynthesis": "search"}.items():
        assert clf.predict(text)[0] == other, text


def test_music_takes_the_music_requests_and_not_the_lights(trained_with_builtins):
    """2026-12-20, on the Voice PE: "Turn off the music." was unknown. It is
    `music`, and never `lights`, whose "off" would switch the house dark."""
    clf = trained_with_builtins
    for text in ("Turn off the music.", "Turn off the music on my home assistant.",
                 "stop the music", "pause the music", "resume the music", "turn the music back on"):
        label, conf = clf.predict(text)
        assert label == "music", f"{text!r} -> {label} ({conf:.2f})"
    for text in ("turn off the lights", "turn off all my home assistant lights", "lights on"):
        assert clf.predict(text)[0] == "lights", text
    assert clf.predict("play never gonna give you up")[0] == "play"


def test_pc_takes_the_pc_requests_and_not_the_lights_or_music(trained_with_builtins):
    """2026-12-24: "turn off my PC and turn it back on or restart it using the
    home assistant" is the `pc` builtin; the lights and the music stay theirs,
    since a `pc` "off" shuts the desktop down."""
    clf = trained_with_builtins
    for text in ("turn off my PC and turn it back on or restart it using the home assistant",
                 "turn off my pc", "restart my pc", "reboot my computer", "turn on my pc",
                 "shut down my computer", "wake up my pc", "is my pc on"):
        label, conf = clf.predict(text)
        assert label == "pc", f"{text!r} -> {label} ({conf:.2f})"
    for text in ("turn off the lights", "turn off all my home assistant lights", "lights on"):
        assert clf.predict(text)[0] == "lights", text
    for text in ("turn off the music", "resume the music"):
        assert clf.predict(text)[0] == "music", text


def test_tv_takes_the_tv_requests_and_nothing_else(trained_with_builtins):
    """2026-12-30: "learn how to turn on and off the TV"."""
    clf = trained_with_builtins
    for text in ("turn on the tv", "Turn off the TV.", "turn the television off", "switch on the tv",
                 "turn on and off the TV", "turn the tv back on", "is the tv on",
                 "can you turn off the TV please", "tv off"):
        label, conf = clf.predict(text)
        assert label == "tv", f"{text!r} -> {label} ({conf:.2f})"
    for text, other in {"turn off the lights": "lights", "lights on": "lights",
                        "turn off the bedroom light": "lights", "turn off the music": "music",
                        "turn off my pc": "pc", "turn on my computer": "pc", "is my pc on": "pc",
                        "play some jazz in the bedroom": "play"}.items():
        assert clf.predict(text)[0] == other, text


def test_play_takes_what_was_said_on_the_voice_pe(trained_with_builtins):
    """2026-12-20: both reached `play`, whose browser played nothing. They
    still must, now that it plays through Music Assistant; and resuming the
    paused music stays `music`."""
    clf = trained_with_builtins
    for text in ("Play my YouTube playlist called Gaming on YouTube Music.",
                 "Start the playlist on YouTube on the whole system.",
                 "play my gaming playlist", "play some jazz in the bedroom",
                 "play songs by queen everywhere"):
        label, conf = clf.predict(text)
        assert label == "play", f"{text!r} -> {label} ({conf:.2f})"
    for text in ("resume the music", "turn the music back on", "stop the music"):
        assert clf.predict(text)[0] == "music", text


def test_gibberish_is_unknown(trained):
    clf, _, _ = trained
    for junk in ("asdf qwer zxcv", "blorp gnnn wibble frotz", ""):
        label, _ = clf.predict(junk)
        assert label == UNKNOWN


def test_explain_returns_a_sorted_ranking(trained):
    clf, _, _ = trained
    p = clf.explain("search black holes")
    assert p.label == "search"
    probs = [prob for _, prob in p.ranking]
    assert probs == sorted(probs, reverse=True)
    assert {lbl for lbl, _ in p.ranking} == set(clf.labels)
    assert 0.0 <= p.similarity <= 1.0001
    label, conf = p              # Prediction still unpacks like a tuple
    assert (label, conf) == (p.label, p.confidence)


def test_versions_pruned_to_three(trained, embedder, embedding_model):
    _, out, _ = trained
    corpus = build_corpus()
    for _ in range(4):
        train(corpus, embedding_model, out)
    versions = sorted(p.name for p in out.glob("v*"))
    assert len(versions) == 3
    assert versions == ["v3", "v4", "v5"]
