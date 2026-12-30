"""Test offline del protocollo pubblico e delle interfacce con cache e provider."""
import asyncio
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"notebooks"))
import recommendation_06_k0_helpers as k0


def group():
    df = pd.read_csv(ROOT/"notebooks/k0_demo/catalog.csv")
    return df.assign(scenario_id="s", k=10, rating=[5,4,1,2,2.5,4.5,5,3,3,3.5])


def test_input_and_determinism():
    g = group().assign(ml_tags="SECRET", ml_rating_mean="SECRET")
    a = k0.prepare(g)
    assert a == k0.prepare(g.iloc[::-1])
    assert "SECRET" not in str(a)
    payload = a["payload"]
    request = k0.ThemeExtractionRequest.model_validate(payload)
    assert request.model_dump(mode="json") == payload
    with pytest.raises(ValueError):
        k0.ThemeExtractionRequest.model_validate(dict(payload, rating=5))
    assert all(set(r)=={"ref","genres","keywords","overview"} for s in payload.values() for r in s)
    assert len(payload["positive"]) == 4 and len(payload["negative"]) == 2
    assert {r["ref"] for r in payload["negative"]} == {6,9}
    for bad in (g.assign(k=0), g.iloc[:-1], g.assign(rating=3.1), g.assign(movieId=3)):
        with pytest.raises(ValueError):
            k0.prepare(bad)


def test_weighted_contrast():
    g = group().assign(tmdb_genres="Shared", tmdb_keywords=None)
    g.loc[g.movieId.isin([318,356,593]),"tmdb_keywords"] = "friendship, friendship"
    f = k0.prepare(g)["features"]
    chosen = [t for t in f if t["selected"]]
    assert len(chosen)==1 and chosen[0]["feature"]=="friendship" and chosen[0]["support"]==2
    assert chosen[0]["score"] == pytest.approx(2/4.5 - .5/2)
    assert not any(t["selected"] for t in f if t["feature"]=="shared")


def test_polarity_and_equivalence():
    examples = k0.read_json(ROOT/"notebooks/k0_demo/examples.json")
    for ex in examples:
        g=group()
        p=k0.prepare(g.assign(rating=g.movieId.astype(str).map(ex["votes"])))
        q=k0.compose(p,ex["themes"])
        assert q["positive_query"] in q["pipeline_query"]
        if q["negative_query"]:
            assert q["negative_query"] in q["pipeline_query"]
            assert "dislike" not in q["negative_query"]
    p=k0.prepare(group())
    for bad in ({"text":"fear","refs":[9]}, {"text":"avoid fear","refs":[7]},
                {"text":"The Shawshank Redemption","refs":[7]}, {"text":"fear","refs":[]}):
        with pytest.raises(ValueError):
            k0.compose(p,dict(positive=bad,negative=dict(text=None,refs=[])))


def test_negative_only_and_all_neutral():
    g=group().assign(rating=3)
    empty={s:dict(text=None,refs=[]) for s in k0.SIDES}
    assert k0.compose(k0.prepare(g),empty)["signal_type"]=="no_signal"
    g.loc[g.movieId==1,"rating"]=1
    q=k0.compose(k0.prepare(g),dict(empty,negative=dict(text="rivalry",refs=[1])))
    assert q["positive_query"] is None and q["negative_query"]=="rivalry"
    assert "negative_single_example" in q["flags"]
    q=k0.compose(k0.prepare(g),empty)
    with pytest.raises(ValueError):
        k0.model_inputs(q)


@pytest.fixture
def project(tmp_path):
    (tmp_path/"configs").mkdir()
    for name in ["recommendation_coldstart_v3.json","llm_profiles_v2.json"]:
        shutil.copy(ROOT/"configs"/name,tmp_path/"configs")
    c=k0.BenchmarkConfig.load(tmp_path)
    (c.base/"inputs").mkdir(parents=True)
    df=group()
    catalog=tmp_path/c.values["catalog_path"]
    df[k0.PUBLIC].assign(ml_tags="SECRET").to_csv(catalog,index=False)
    ss, vv = [], []
    for u in range(60):
        for rep in range(3):
            sid=f"s{u}-{rep}"
            ss.append(dict(scenario_id=sid,userId=u+1,rep=rep,split="test" if u>=10 else "validation"))
            for r in df.itertuples():
                rating = max(3,r.rating) if rep==1 else r.rating
                vv.append(dict(scenario_id=sid,k=10,movieId=r.movieId,rating=rating))
            vv.append(dict(scenario_id=sid,k=1,movieId=999,rating=3))
    files={}
    for name,rows in [("scenarios",ss),("visible_interactions",vv)]:
        path="inputs/"+name+".csv"
        pd.DataFrame(rows).to_csv(c.base/path,index=False)
        files[path]=k0.file_hash(c.base/path)
    k0.write_json_once(c.base/"protocol_manifest.json",dict(files=files,config_hash=c.fingerprint,
                                                          catalog_hash=k0.file_hash(catalog)))
    return tmp_path


class Local:
    def __init__(self):
        self.calls=0
        self.fail_at=None

    def get(self, name):
        return self

    async def generate_structured(self, **kw):
        self.calls+=1
        if self.calls==self.fail_at:
            raise TimeoutError
        assert "SECRET" not in kw["user_prompt"]
        payload=json.loads(kw["user_prompt"])
        return SimpleNamespace(value={s:dict(text=("hope" if s=="positive" else "crime") if rows else None,
                                            refs=[r["ref"] for r in rows[:2]]) for s,rows in payload.items()})


def run(root, provider, stage="preview", n=2, **kwargs):
    return asyncio.run(k0.generate(root,stage,max_new_calls=n,provider_factory=lambda _:provider,**kwargs))


def test_review_resume_and_exports(project):
    fake=Local()
    with pytest.raises(ValueError):
        run(project,fake,n=1)
    with pytest.raises(ValueError):
        run(project,fake,"test",n=150)
    assert fake.calls==0
    fake.fail_at=2
    with pytest.raises(RuntimeError):
        run(project,fake)
    path=run(project,fake,n=1)
    assert fake.calls==3
    assert run(project,fake,n=0)==path
    first=k0.read_json(path)["rows"]
    assert [r["signal_type"] for r in first]==["mixed","positive_only"]
    approved=k0.file_hash(path)
    with pytest.raises(ValueError):
        run(project,fake,"validation",30,approval=approved,recipe=k0.Recipe(keywords=0))
    val=run(project,fake,"validation",28,approval=approved)
    rows=k0.read_json(val)["rows"]
    assert len(rows)==30 and all(r in rows for r in first)
    assert sum(r["pool_1B"] for r in rows)==5
    with pytest.raises(ValueError):
        run(project,fake,"test",150,approval=approved)
    test=run(project,fake,"test",150,approval=k0.file_hash(val))
    testrows=k0.read_json(test)["rows"]
    assert len(testrows)==150 and sum(r["pool_1B"] for r in testrows)==15
    assert set(r["userId"] for r in rows).isdisjoint(r["userId"] for r in testrows)
    assert fake.calls==181
    for r in rows+testrows:
        mi=k0.model_inputs(r)
        assert len(mi["exclude_movie_ids"])==10 and 999 not in mi["exclude_movie_ids"]
        assert r["k"]==0 and r["source_k"]==10
        assert mi["gte_direct"][0] in mi["pipeline"]


def test_manifest_guard(project):
    c=k0.BenchmarkConfig.load(project)
    with (c.base/"inputs/visible_interactions.csv").open("a") as f:
        f.write("unauthorized edit")
    with pytest.raises(ValueError,match="Impronta"):
        k0.plan(project)


def test_disjoint_users():
    df=pd.DataFrame(dict(scenario_id=list("abc"),userId=[1]*3,rep=[0,1,2],
                         split=["validation","validation","test"]))
    with pytest.raises(ValueError,match="split"):
        k0._selection(df,"preview",1)
