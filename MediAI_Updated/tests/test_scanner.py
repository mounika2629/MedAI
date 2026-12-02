"""Synthetic end-to-end API regression tests; no Supabase access."""
import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'backend'))
from fastapi.testclient import TestClient
from main import app
from report_ocr import SCHEMA, convert
C=TestClient(app)
EXPECTED={
'diabetes':dict(zip('preg glucose bp skin ins bmi ped'.split(),[2,168,86,32,145,31.4,.627])),
'heart':dict(zip('fbs cp bp chol restecg maxhr exang oldpeak slope vessels thal'.split(),['Yes','4',150,265,'2',118,'Yes',2.4,'2','2','7'])),
'liver':dict(zip('tb db tp alb ag sgpt sgot alp'.split(),[3.6,1.4,6.2,2.8,.82,145,112,310])),
'kidney':dict(zip('bp sg al su rbc pc pcc ba bgr bu sc sod pot hemo pcv wc rc htn dm cad appet pe ane'.split(),[92,'1.015','3','2','abnormal','abnormal','present','present',186,68,2.6,132,5.4,10.2,32,11200,3.6,'yes','yes','yes','poor','yes','yes'])),
'breast':dict(zip(SCHEMA['breast'],[17.99,10.38,122.8,1001,.1184,.2776,.3001,.1471,.2419,.07871,1.095,.9053,8.589,153.4,.006399,.04904,.05373,.01587,.03003,.006193,25.38,17.33,184.6,2019,.1622,.6656,.7119,.2654,.4601,.1189]))}

def scan(module):
 p=ROOT/'test_reports'/f'{module}_test.png'; return C.post('/api/scan-report',files={'file':(p.name,p.read_bytes(),'image/png')},data={'module':module})

def payload(module, fields, patient):
 # Mirror the existing browser API contract; no test data in production parser.
 maps={'diabetes':'pregnancies glucose blood_pressure skin_thickness insulin bmi diabetes_pedigree_function', 'heart':'fbs cp trestbps chol restecg thalach exang oldpeak slope ca thal','liver':'total_bilirubin direct_bilirubin total_proteins albumin albumin_and_globulin_ratio alamine_aminotransferase aspartate_aminotransferase alkaline_phosphotase','kidney':'bp sg al su rbc pc pcc ba bgr bu sc sod pot hemo pcv wc rc htn dm cad appet pe ane', 'breast':'mean_radius mean_texture mean_perimeter mean_area mean_smoothness mean_compactness mean_concavity mean_concave_points mean_symmetry mean_fractal_dimension radius_error texture_error perimeter_error area_error smoothness_error compactness_error concavity_error concave_points_error symmetry_error fractal_dimension_error worst_radius worst_texture worst_perimeter worst_area worst_smoothness worst_compactness worst_concavity worst_concave_points worst_symmetry worst_fractal_dimension'}
 d=dict(zip(maps[module].split(),(fields[k] for k in SCHEMA[module])))
 if module!='breast': d['age']=patient['age']
 if module=='heart': d.update(sex=int(patient['sex']=='Male'),fbs=int(d['fbs']=='Yes'),exang=int(d['exang']=='Yes'))
 if module=='liver': d['gender']=patient['sex']
 if module=='diabetes': d['pregnancies']=int(d['pregnancies'])
 return d
class ScannerTests(unittest.TestCase):
 def test_all_five_reports_and_prediction_parity(self):
  for m, expected in EXPECTED.items():
   with self.subTest(module=m):
    r=scan(m); self.assertEqual(r.status_code,200,r.text); j=r.json(); actual={k:v['value'] for k,v in j['extracted_values'].items()}; self.assertEqual(actual,expected); self.assertEqual(j['patient'],{'age':50,'sex':'Female'}); self.assertEqual(j['missing_fields'],[])
    endpoint='/api/predict-'+('breast-cancer' if m=='breast' else m)
    a=C.post(endpoint,data=payload(m,expected,{'age':50,'sex':'Female'})); b=C.post(endpoint,data=payload(m,actual,j['patient'])); self.assertEqual(a.status_code,200,a.text); self.assertEqual(b.status_code,200,b.text); self.assertEqual(a.json(),b.json()); print(m,len(actual),'fields:',a.json().get('risk_probability',a.json().get('malignant_risk_probability')),flush=True)
 def test_invalid_uploads(self):
  for content,ctype,code in [(b'bad','image/png',422),(b'','image/png',400),(b'x','text/plain',400),(b'x'*(5*1024*1024+1),'image/png',400)]:
   r=C.post('/api/scan-report',files={'file':('x.png',content,ctype)},data={'module':'diabetes'});self.assertEqual(r.status_code,code,r.text)
 def test_wrong_module_missing(self):
  p=ROOT/'test_reports'/'liver_test.png';r=C.post('/api/scan-report',files={'file':(p.name,p.read_bytes(),'image/png')},data={'module':'diabetes'});self.assertEqual(r.status_code,200); self.assertEqual(r.json()['extracted_values'],{}); self.assertEqual(set(r.json()['missing_fields']),set(SCHEMA['diabetes']))
 def test_conservative_conversion(self):
  self.assertIsNone(convert('138','mmHg','mmhg','','diabetes','bp','blood pressure'))
  self.assertIsNone(convert('8','unknown','mg/dl','','diabetes','glucose','glucose'))
  self.assertAlmostEqual(convert('10','mmol/L','mg/dl','','diabetes','glucose','glucose'),180.182)
  self.assertEqual(convert('1.02','','','1.005|1.020','kidney','sg','specific gravity'),'1.020')
if __name__=='__main__': unittest.main(verbosity=2)
