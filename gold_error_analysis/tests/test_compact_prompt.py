"""Reference compaction preserves notes, rules, schema IDs and audit provenance."""
import copy
import json

from gold_error_analysis import data, run
from test_gold_analysis import source, setup_case, server, invoke


def test_every_note_and_reference_text_is_preserved_without_repeating_paths(source, monkeypatch):
    case, _, system, template = setup_case(monkeypatch, source)
    compact = run.model_reference(case)
    original = case['reference_context']
    assert set(compact['rules']) == set(original['rules'])
    for rid, rule in original['rules'].items():
        row = dict(zip(compact['rule_columns'], compact['rules'][rid]))
        assert row['text'] == rule['text']
        assert row['kind'] == rule['kind']
        assert row['owner'] == rule['owner']
        assert 'location' not in row
        assert rule['location']  # Still retained in the authoritative audit input.
        assert rule['sha256'] and rule['url']
    for code, matched in original['index_matches'].items():
        assert compact['index_matches'][code]['shown'] == matched['shown']
    assert [dict(zip(compact['code_columns'], row)) for row in compact['code_checks']] == [
        {k: r[k] for k in ('original_code','normalized_code','status','description')}
        for r in original['code_checks']]
    user = run.messages(case, system, template)[1]['content']
    assert data.catalogue(case)[1] in user
    assert run.compact_json(case['model_differences']) in user
    assert case['predicted_codes'] == ['I10','Z87.891']
    assert case['gold_codes'] == ['I11.9','Z87.891']


def test_large_xml_metadata_does_not_inflate_model_input(source, monkeypatch):
    case, _, system, template = setup_case(monkeypatch, source)
    long_case = copy.deepcopy(case)
    for rule in long_case['reference_context']['rules'].values():
        rule['location'] = '/diag[XML_AUDIT_PATH]' * 1000
        rule['url'] = 'https://official.example/' + 'AUDIT_ONLY_URL/' * 1000
    assert run.messages(long_case, system, template) == run.messages(case, system, template)
    assert 'XML_AUDIT_PATH' in json.dumps(long_case['reference_context'])


def test_preflight_records_actual_input_size_and_required_context(source, monkeypatch):
    calls = server(monkeypatch, count=65000)
    assert invoke(monkeypatch, source, '--preflight-only') == 1
    assert not calls
    plan = json.loads((source[0] / 'out/preflight_plan.json').read_text())
    row = plan['requests'][0]
    assert row['prompt_tokens'] == 65000
    assert row['required_total_tokens_minimum'] == 65000 + 2048 + 64
    assert row['source_note_characters'] > 0
    assert row['prompt_characters'] > row['source_note_characters']
