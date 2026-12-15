"""Synthetic, non-clinical intent classification demonstration."""
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report
DATA = {
 'appointment_info':['appointment booking information','schedule appointment information','appointment opening hours','appointment availability','appointment rescheduling','appointment cancellation'],
 'account_help':['account password help','account login issue','account registration help','account access problem','account reset request','account profile update'],
 'service_info':['service location information','service contact information','service opening hours','service directory request','service availability information','service website information']}
def build_model():
 return make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LinearSVC(random_state=42))
def dataset():
 return [(s,k) for k,items in DATA.items() for s in items]
def main():
 x,y=zip(*dataset()); model=build_model()
 pred=cross_val_predict(model,x,y,cv=StratifiedKFold(3,shuffle=True,random_state=42))
 print(classification_report(y,pred,zero_division=0))
if __name__=='__main__': main()
