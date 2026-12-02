"""Disease-specific OCR; ambiguous or missing values are not invented."""
import os, re, io, shutil
from pathlib import Path
from PIL import Image, ImageOps
import pytesseract
os.environ.setdefault('OMP_THREAD_LIMIT','2')
win=Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe')
pytesseract.pytesseract.tesseract_cmd=os.getenv('TESSERACT_CMD') or shutil.which('tesseract') or (str(win) if win.exists() else 'tesseract')
# Existing frontend IDs: labels, target unit, allowed categorical values.
SCHEMA={
'diabetes':{
'preg':('pregnancies|number of pregnancies','',''), 'glucose':('fasting blood glucose|fasting glucose|glucose|blood glucose|plasma glucose|fasting blood sugar','mg/dl',''), 'bp':('diastolic blood pressure|blood pressure','mmhg',''), 'skin':('skin thickness','mm',''), 'ins':('insulin|serum insulin','uu/ml',''), 'bmi':('bmi|body mass index','kg/m2',''), 'ped':('diabetes pedigree function|diabetes pedigree','','')},
'heart':{
'fbs':('fasting blood glucose|fasting glucose|fasting blood sugar|fasting blood sugar > 120 mg/dl|fbs','mg/dl','Yes|No'), 'cp':('chest pain type|chest pain type (1-4)','','1|2|3|4'), 'bp':('resting blood pressure|resting systolic blood pressure','mmhg',''), 'chol':('total cholesterol|serum cholesterol|cholesterol','mg/dl',''), 'restecg':('resting ecg|resting ecg (0-2)','','0|1|2'), 'maxhr':('maximum heart rate|max heart rate','bpm',''), 'exang':('exercise-induced angina|exercise induced angina','','Yes|No'), 'oldpeak':('st depression|st depression (oldpeak)|oldpeak','',''), 'slope':('st segment slope|st segment slope (1-3)','','1|2|3'), 'vessels':('major vessels|number of major vessels','','0|1|2|3'), 'thal':('thalassemia|thal code','','3|6|7')},
'liver':{'tb':('total bilirubin|bilirubin total','mg/dl',''), 'db':('direct bilirubin|bilirubin direct','mg/dl',''), 'tp':('total protein|total proteins|protein total','g/dl',''), 'alb':('albumin|serum albumin','g/dl',''), 'ag':('a/g ratio|albumin/globulin ratio|albumin globulin ratio|albumin and globulin ratio','',''), 'sgpt':('sgpt (alt)|sgpt|alt|alanine aminotransferase','u/l',''), 'sgot':('sgot (ast)|sgot|ast|aspartate aminotransferase','u/l',''), 'alp':('alkaline phosphatase|alp','u/l','')},
'kidney':{'bp':('diastolic blood pressure|blood pressure','mmhg',''), 'sg':('specific gravity','','1.005|1.010|1.015|1.020|1.025'), 'al':('urine albumin','','0|1|2|3|4|5'), 'su':('urine sugar','','0|1|2|3|4|5'), 'rbc':('red blood cells|urine red blood cells','','normal|abnormal'), 'pc':('pus cells','','normal|abnormal'), 'pcc':('pus cell clumps','','notpresent|present'), 'ba':('bacteria','','notpresent|present'), 'bgr':('random blood glucose|blood glucose random|random blood sugar','mg/dl',''), 'bu':('blood urea|urea','mg/dl',''), 'sc':('serum creatinine|creatinine','mg/dl',''), 'sod':('serum sodium|sodium','meq/l',''), 'pot':('serum potassium|potassium','meq/l',''), 'hemo':('hemoglobin|haemoglobin','g/dl',''), 'pcv':('packed cell volume|hematocrit|pcv','%',''), 'wc':('white blood cell count|wbc count','cells/ul',''), 'rc':('red blood cell count|rbc count','million/ul',''), 'htn':('hypertension','','yes|no'), 'dm':('diabetes','','yes|no'), 'cad':('coronary artery disease','','yes|no'), 'appet':('appetite','','good|poor'), 'pe':('pedal edema|pedal oedema','','yes|no'), 'ane':('anemia|anaemia','','yes|no')},'breast':{}}
features='radius texture perimeter area smoothness compactness concavity concave_points symmetry fractal_dimension'.split()
for ids,pre,post in [('mr mt mp ma ms mcomp mc mcp msym mfd','mean ',''),('re te pe ae se ce coe cpe syme fde','',' error'),('wr wt wp wa ws wcomp wconc wcp wsym wfd','worst ','')]:
 for k,l in zip(ids.split(),features): SCHEMA['breast'][k]=(pre+l.replace('_',' ')+post,'','')
def norm(s): return ' '.join(s.lower().replace('–','-').replace('µ','u').replace('μ','u').replace('²','2').replace('³','3').split())
def rows_from_data(d):
 words=[]
 for i,t in enumerate(d['text']):
  if not t.strip(): continue
  x,y,w,h=[d[k][i] for k in ('left','top','width','height')]; words.append((x,y+h/2,w,h,t.strip(),float(d['conf'][i])))
 rows=[]
 for w in sorted(words,key=lambda w:w[1]):
  if rows and abs(w[1]-rows[-1][0][1])<=max(5,min(w[3],rows[-1][0][3])*.55): rows[-1].append(w)
  else: rows.append([w])
 return [sorted(r,key=lambda w:w[0]) for r in rows]
NUM=r'[-+]?\d+(?:\.\d+)?'
def convert(raw,unit,target,choices,module,key,label):
 raw=raw.strip(); u=norm(unit).replace(' ',''); target=norm(target)
 if key=='bp':
  m=re.fullmatch(r'(\d+)\s*/\s*(\d+)',raw)
  if m: raw=m.group(1 if module=='heart' else 2)
  elif module!='heart' and 'diastolic' not in label: return None
 if choices:
  clean=norm(raw).replace(' ','')
  if key=='fbs':
   if clean in ('yes','no') and ('120' in label or label=='fbs'): return clean.capitalize()
   if not re.fullmatch(NUM,raw): return None
   if u=='mmol/l': return 'Yes' if float(raw)*18.0182>120 else 'No'
   return ('Yes' if float(raw)>120 else 'No') if u=='mg/dl' else None
  for c in choices.split('|'):
   if clean==norm(c).replace(' ',''): return c
   if re.fullmatch(NUM,raw) and re.fullmatch(NUM,c) and float(raw)==float(c): return c
  return None
 if not re.fullmatch(NUM,raw): return None
 n=float(raw)
 if target and u!=target:
  factors={('mg/dl','mmol/l','glucose'):18.0182,('mg/dl','mmol/l','bgr'):18.0182,('mg/dl','mmol/l','chol'):38.67,('mg/dl','umol/l','sc'):1/88.4,('mg/dl','umol/l','tb'):1/17.1,('mg/dl','umol/l','db'):1/17.1,('g/dl','g/l','tp'):.1,('g/dl','g/l','alb'):.1,('g/dl','g/l','hemo'):.1,('cells/ul','10^3/ul','wc'):1000,('million/ul','10^6/ul','rc'):1,('uu/ml','uiu/ml','ins'):1,('u/l','iu/l','sgpt'):1,('u/l','iu/l','sgot'):1,('u/l','iu/l','alp'):1,('meq/l','mmol/l','sod'):1,('meq/l','mmol/l','pot'):1}
  factor=factors.get((target,u,key))
  if factor is None: return None
  n*=factor
 return n

def parse_layout(data,module):
 rows=rows_from_data(data); result={}; conflicts=set(); header=None; lines=[]
 for row in rows:
  line=' '.join(w[4] for w in row); lines.append(line); words={norm(w[4]).strip(':'):w[0] for w in row}
  if ('result' in words or 'value' in words) and any(x in words for x in ('investigation','test','parameter','measurement')):
   header=(words.get('result',words.get('value')),words.get('unit',words.get('units')),words.get('reference',words.get('range'))); continue
  if not header: continue
  rx,ux,ref=header; tol=max(8,round(row[0][3]*.65)); label=norm(' '.join(w[4] for w in row if w[0]<rx-tol)).strip(':')
  raw=' '.join(w[4] for w in row if w[0]>=rx-tol and (ux is None or w[0]<ux-tol) and (ref is None or w[0]<ref-tol))
  unit=' '.join(w[4] for w in row if ux is not None and w[0]>=ux-tol and (ref is None or w[0]<ref-tol))
  for key,(aliases,target,choices) in SCHEMA[module].items():
   if label not in aliases.split('|'): continue
   val=convert(raw,unit,target,choices,module,key,label)
   if val is None: continue
   if key in result and result[key]['value']!=val: conflicts.add(key)
   result[key]={'value':val,'unit':target,'source_value':raw,'source_unit':unit,'source_line':line,'requires_review':True,'confidence':round(min(w[5] for w in row),1)}
 for key in conflicts: result.pop(key,None)
 text='\n'.join(lines); age=re.search(r'\bage\s*[: ]\s*(\d{1,3})\b',text,re.I); sex=re.search(r'\b(?:gender|sex)\s*[: ]\s*(female|male)\b',text,re.I)
 return result,{'age':int(age.group(1)) if age else None,'sex':sex.group(1).capitalize() if sex else None},text

def scan_image(contents,module):
 image=Image.open(io.BytesIO(contents))
 if image.width*image.height>20_000_000: raise ValueError('Image exceeds 20 megapixels')
 image=ImageOps.exif_transpose(image).convert('L')
 if image.width<1000 and image.width*image.height<=5_000_000: image=image.resize((image.width*2,image.height*2),Image.Resampling.LANCZOS)
 image=ImageOps.autocontrast(image); best=None
 for psm in (6,4,11):
  data=pytesseract.image_to_data(image,config=f'--oem 3 --psm {psm}',output_type=pytesseract.Output.DICT,timeout=20)
  parsed=parse_layout(data,module)
  if best is None or len(parsed[0])>len(best[0]): best=parsed
  if len(parsed[0])==len(SCHEMA[module]): break
 return best
