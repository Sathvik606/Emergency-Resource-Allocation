from pathlib import Path
from functools import lru_cache
import joblib
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
router=APIRouter(prefix='/nlp',tags=['NLP simulation'])
MODEL=Path(__file__).resolve().parents[2]/'models'/'symptom_classifier.joblib'
@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL)
class SymptomInput(BaseModel):
    text: str=Field(min_length=5,max_length=2000)
@router.post('/predict')
def predict(body: SymptomInput):
    if not MODEL.is_file():
        raise HTTPException(503,'Train the NLP model locally first.')
    text=' '.join(body.text.lower().split())
    if len(text)<5:
        raise HTTPException(422,'Enter a nonempty symptom description.')
    model=load_model()
    if model[0].transform([text]).nnz==0:
        return {'predicted_label':None,'simulation':True,'requires_review':True,'notice':'No recognized features; human review required.'}
    return {'predicted_label':str(model.predict([text])[0]),'simulation':True,'requires_review':True,'notice':'Research classifier only; not a diagnosis, triage or dispatch decision.'}
