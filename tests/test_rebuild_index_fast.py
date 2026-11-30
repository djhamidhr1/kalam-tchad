"""Index contract tests; no external API calls."""
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile
import faiss
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rebuild_index_fast as fast
import upload_corpus_colab as colab

class FastIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.corpus = self.root / "corpus.jsonl"
        self.rows = [{"id": "abc", "text": "abu = pere", "source": "lexique"},
                     {"id": 123, "text": "Fi l-bidaaya", "source": "Bible"},
                     {"id": "def", "text": "abu = pere", "source": "autre"}]
        self.write_corpus()
        self.artifact = self.root / "artifact"
        self.artifact.mkdir()
        vectors = np.zeros((3, fast.DIM), dtype="float32")
        vectors[0, 0] = vectors[2, 0] = 1
        vectors[1, 1] = 1
        self.write_artifact(vectors)
    def write_corpus(self):
        self.corpus.write_text("\n".join(json.dumps(r) for r in self.rows)+"\n", encoding="utf-8")
    def write_artifact(self, vectors):
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(self.artifact/"vectors.faiss"))
        (self.artifact/"ids.json").write_text(json.dumps([r["id"] for r in self.rows]))
        metadata = {"corpus_sha256":fast.sha256(self.corpus),"model":fast.MODEL,"format":1}
        (self.artifact/"metadata.json").write_text(json.dumps(metadata))
        self.manifest = {**metadata,"dimension":fast.DIM,"count":len(self.rows),"full_count":len(self.rows),
                         "normalized":True,"metric":"inner_product"}
        self.update_manifest()
    def update_manifest(self):
        self.manifest["artifacts"]={n:fast.sha256(self.artifact/n) for n in fast.FILES[:-1]}
        (self.artifact/"build_manifest.json").write_text(json.dumps(self.manifest))
    def bundle(self):
        path=self.root/"result.zip"
        with zipfile.ZipFile(path,"w") as archive:
            for name in fast.FILES: archive.write(self.artifact/name,name)
        return path
    def test_valid_contract_preserves_numeric_ids_and_original_order(self):
        self.assertEqual(fast.inspect_artifact(self.artifact,self.corpus)["count"],3)
        index=faiss.read_index(str(self.artifact/"vectors.faiss"))
        self.assertEqual(index.search(np.eye(1,fast.DIM,dtype="float32"),1)[0][0,0],1)
    def test_reject_duplicate_and_bool_ids(self):
        self.rows[1]["id"]=True;self.write_corpus()
        with self.assertRaisesRegex(ValueError,"Invalid id"):fast.load_corpus(self.corpus)
        self.rows[0]["id"],self.rows[1]["id"]="123",123;self.write_corpus()
        with self.assertRaisesRegex(ValueError,"Duplicate"):fast.load_corpus(self.corpus)
    def test_reject_stale_corpus(self):
        self.rows[0]["text"]+=" changed";self.write_corpus()
        with self.assertRaisesRegex(ValueError,"mismatch"):fast.inspect_artifact(self.artifact,self.corpus)
    def test_reject_wrong_id_order_even_with_matching_checksums(self):
        (self.artifact/"ids.json").write_text(json.dumps([123,"abc","def"]));self.update_manifest()
        with self.assertRaisesRegex(ValueError,"IDs"):fast.inspect_artifact(self.artifact,self.corpus)
    def test_reject_corrupt_files(self):
        with (self.artifact/"vectors.faiss").open("ab") as stream:stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError,"Corrupt"):fast.inspect_artifact(self.artifact,self.corpus)
    def test_reject_zero_vectors_and_partial_indexes(self):
        self.write_artifact(np.zeros((3,fast.DIM),dtype="float32"))
        with self.assertRaisesRegex(ValueError,"normalized"):fast.inspect_artifact(self.artifact,self.corpus)
        self.manifest["count"]=2;self.update_manifest()
        with self.assertRaisesRegex(ValueError,"Partial"):fast.inspect_artifact(self.artifact,self.corpus)
    def test_reject_path_traversal(self):
        path=self.root/"unsafe.zip"
        with zipfile.ZipFile(path,"w") as archive:archive.writestr("../escape.txt",b"bad")
        with self.assertRaisesRegex(ValueError,"members"):fast.unpack_artifact(path,self.artifact,1024)
        self.assertFalse((self.root/"escape.txt").exists())
    def test_cuda_oom_reduces_batch_and_preserves_normalized_float32(self):
        calls=[]
        class Model:
            def encode(self,texts,batch_size,**kwargs):
                calls.append(batch_size)
                if batch_size>2:raise RuntimeError("CUDA out of memory")
                return np.ones((len(texts),fast.DIM),dtype="float16")
        fake=types.SimpleNamespace(inference_mode=contextlib.nullcontext,
                                  cuda=types.SimpleNamespace(empty_cache=lambda:None))
        with patch.dict(sys.modules,{"torch":fake}):
            vectors,batch=fast.encode_block(Model(),["a","b"],8,"cuda")
        self.assertEqual(calls,[8,4,2]);self.assertEqual(batch,2)
        self.assertEqual(vectors.dtype,np.dtype("float32"))
        np.testing.assert_allclose(np.linalg.norm(vectors,axis=1),1,atol=2e-4)
    @unittest.skipIf(sys.platform == "win32", "fcntl : Linux uniquement")
    def test_validation_does_not_touch_live_index(self):
        live=self.root/"index";live.mkdir();(live/"old-marker").write_text("old")
        args=types.SimpleNamespace(project=self.root,artifact=self.bundle(),validate_only=True,restart=False)
        fast.install(args)
        self.assertEqual((live/"old-marker").read_text(),"old");self.assertFalse(live.is_symlink())
    @unittest.skipIf(sys.platform == "win32", "fcntl : Linux uniquement")
    def test_install_backs_up_original_and_switches_validated_directory(self):
        live=self.root/"index";live.mkdir();(live/"old-marker").write_text("old")
        args=types.SimpleNamespace(project=self.root,artifact=self.bundle(),validate_only=False,restart=False)
        fast.install(args)
        self.assertTrue(live.is_symlink());fast.inspect_artifact(live,self.corpus)
        backups=list(self.root.glob("index.backup-*"))
        self.assertEqual(len(backups),1);self.assertEqual((backups[0]/"old-marker").read_text(),"old")
        fast.install(args)
        self.assertTrue(live.is_symlink());self.assertEqual(len(list(self.root.glob("index.backup-*"))),1)
    def test_install_refuses_old_builder(self):
        args=types.SimpleNamespace(project=self.root,artifact=self.bundle(),validate_only=False,restart=False)
        with patch.object(fast,"old_build_running",return_value=True):
            with self.assertRaisesRegex(RuntimeError,"still running"):fast.install(args)
        self.assertFalse((self.root/"index").exists())
    @unittest.skipIf(sys.platform == "win32", "fcntl : Linux uniquement")
    def test_invalid_replacement_never_stops_the_legacy_job(self):
        with (self.artifact/"vectors.faiss").open("ab") as stream:stream.write(b"bad")
        args=types.SimpleNamespace(project=self.root,artifact=self.bundle(),validate_only=False,restart=False,replace_legacy=True)
        with patch.object(fast,"old_build_running",return_value=True), patch.object(fast,"stop_legacy_build") as stop:
            with self.assertRaisesRegex(ValueError,"Corrupt"):fast.install(args)
            stop.assert_not_called()
    @unittest.skipIf(sys.platform == "win32", "fcntl : Linux uniquement")
    def test_validate_only_never_stops_the_legacy_job(self):
        args=types.SimpleNamespace(project=self.root,artifact=self.bundle(),validate_only=True,restart=False,replace_legacy=True)
        with patch.object(fast,"old_build_running",return_value=True), patch.object(fast,"stop_legacy_build") as stop:
            fast.install(args)
            stop.assert_not_called()
    @unittest.skipIf(sys.platform == "win32", "fcntl : Linux uniquement")
    def test_explicit_replacement_stops_legacy_only_after_validating(self):
        state={"running":True}
        def stop(root):state["running"]=False
        args=types.SimpleNamespace(project=self.root,artifact=self.bundle(),validate_only=False,restart=False,replace_legacy=True)
        with patch.object(fast,"old_build_running",side_effect=lambda root:state["running"]), patch.object(fast,"stop_legacy_build",side_effect=stop) as stopper:
            fast.install(args)
            stopper.assert_called_once_with(self.root)
        fast.inspect_artifact(self.root/"index",self.corpus)
    def test_notebook_code_compiles_and_contains_no_private_key(self):
        book=colab.notebook({"id":"20261110T120000Z-deadbeef"},"private-drive-id")
        for cell in book["cells"]:
            if cell["cell_type"]=="code":compile("".join(cell["source"]),"colab-cell","exec")
        text=json.dumps(book)
        self.assertNotIn("StrictHostKeyChecking=no",text)
        self.assertNotIn("BEGIN OPENSSH PRIVATE KEY",text)
        self.assertIn("cuda",text)
    def test_api_loader_accepts_integer_ids_without_triggering_cpu_rebuild(self):
        if not (ROOT/"rag_search.py").is_file():self.skipTest("Server checkout only")
        from rag_search import RAGSearch
        class Encoder:
            def __init__(self,*a,**kw):pass
            def get_sentence_embedding_dimension(self):return fast.DIM
        with patch.dict(sys.modules,{"sentence_transformers":types.SimpleNamespace(SentenceTransformer=Encoder)}):
            rag=RAGSearch(self.corpus,self.artifact)
        with patch.object(rag,"build",side_effect=AssertionError("Unexpected CPU rebuild")):rag.load_or_build()
        self.assertEqual(rag.index.ntotal,3);self.assertEqual(rag.rows[1]["id"],123)

if __name__=="__main__":unittest.main()
