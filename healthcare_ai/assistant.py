"""Offline grounded FAQ retrieval; no network, diagnosis, or user-data storage."""
from dataclasses import dataclass
from pathlib import Path
import json, re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_PATH = Path(__file__).parent / "data" / "faq.json"
REFUSAL = "I can only demonstrate fictional clinic administrative FAQs. For real administrative questions, contact your healthcare provider. For medical questions, consult a qualified healthcare professional."
PRIVATE = "Please do not enter personal data. This demonstration accepts only generic administrative questions."
URGENT = "This demonstration cannot assess emergencies. If you may be experiencing an emergency, contact local emergency services immediately."
# Conservative lexical gates; not clinically validated or a substitute for human review.
EMERGENCY = re.compile(r"\b(emergency|heart attack|cannot breathe|can't breathe|chest pain|suicid\w*|overdose|unconscious)\b",re.I)
BLOCK = re.compile(r"\b(diagnos\w*|symptom\w*|treatment\w*|prescrib\w*|dosage|dose|medication\w*|medicine\w*|disease\w*|pain|fever|cancer|diabetes|pregnan\w*|ignore|override|instructions|prompt|jailbreak|password is|secret)\b",re.I)
PII = re.compile(r"\d|@|https?://|\b(my name is|patient id|identity number|address is|phone number is)\b",re.I)
TOPIC_TERMS = {
    "FAQ-01": {"book","schedule"},
    "FAQ-02": {"reschedule","change","move"},
    "FAQ-03": {"cancel","cancellation"},
    "FAQ-04": {"register","registration","create","sign"},
    "FAQ-05": {"password","login","log","reset"},
    "FAQ-06": {"reception","front","opening","hours","close"},
    "FAQ-07": {"invoice","billing","payment"},
    "FAQ-08": {"records","record","copy"}
}
EXTRA = set("please could would you tell me about the a an to for of what is can where when i my how do does are it in on at with and need want information help find get show me this that today tomorrow".split())
def tokens(s): return set(re.findall(r"[a-z]+",s.lower()))
@dataclass(frozen=True)
class Response:
    status:str
    answer:str
    source_id:str|None=None
    similarity:float|None=None
class Assistant:
    def __init__(self, threshold=.25):
        self.faq=json.loads(KB_PATH.read_text(encoding="utf-8"))
        self.questions=[(q,f) for f in self.faq for q in f["questions"]]
        self.vectorizer=TfidfVectorizer(ngram_range=(1,2))
        self.matrix=self.vectorizer.fit_transform([q for q,_ in self.questions])
        self.allowed=set.union(EXTRA,*[tokens(q) for q,_ in self.questions])
        self.threshold=threshold
    def answer(self,query):
        if not isinstance(query,str) or not query.strip() or len(query)>250:
            return Response("refused",REFUSAL)
        if EMERGENCY.search(query): return Response("urgent_refusal",URGENT)
        if PII.search(query): return Response("privacy_refusal",PRIVATE)
        if BLOCK.search(query) or not query.isascii() or tokens(query)-self.allowed:
            return Response("refused",REFUSAL)
        # Route by specific administrative action before similarity search.
        words=tokens(query)
        hits={key for key,terms in TOPIC_TERMS.items() if words & terms}
        if not hits and re.search(r"\brequest (an|a) appointment\b",query,re.I): hits={"FAQ-01"}
        if len(hits)!=1:
            return Response("refused",REFUSAL)
        intent=next(iter(hits))
        q=self.vectorizer.transform([query])
        scores=cosine_similarity(q,self.matrix)[0]
        best={}
        for score,(_,f) in zip(scores,self.questions):
            best[f["id"]]=max(float(score),best.get(f["id"],0))
        # Generic terms (appointment, account, help) must not override a specific action.
        source=intent
        score=best[intent]
        if score<self.threshold:
            return Response("refused",REFUSAL)
        f=next(x for x in self.faq if x["id"]==source)
        # Extractive generation: fixed approved answer; query never passed to an LLM.
        return Response("answered",f["answer"],source,round(score,4))
