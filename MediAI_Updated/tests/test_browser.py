"""Optional browser smoke test. Uses synthetic in-memory auth state, never live Supabase."""
from pathlib import Path
import subprocess, sys, time, urllib.request
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
procs=[]
def server(args,cwd,url):
 p=subprocess.Popen([sys.executable,*args],cwd=cwd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);procs.append(p)
 for _ in range(100):
  try:
   urllib.request.urlopen(url,timeout=1).close(); return
  except Exception: time.sleep(.1)
 raise RuntimeError('Server did not start: '+url)
try:
 server(['-m','uvicorn','main:app','--host','127.0.0.1','--port','8000'],ROOT/'backend','http://127.0.0.1:8000/api/health')
 server(['-m','http.server','5500','--bind','127.0.0.1'],ROOT,'http://127.0.0.1:5500/frontend/home.html')
 with sync_playwright() as pw:
  import shutil
  exe=shutil.which('chromium') or shutil.which('chromium-browser')
  browser=pw.chromium.launch(executable_path=exe,headless=True,args=['--no-sandbox']);page=browser.new_page(accept_downloads=True)
  page.route('**/*',lambda route: route.continue_() if route.request.url.startswith(('http://127.0.0.1:','blob:','data:')) else route.abort())
  page.goto('http://127.0.0.1:5500/frontend/home.html');page.evaluate("""() => {loggedIn=true; profileDone=true; currentName='Test Patient'; currentPhone='QA'; currentAge=50; currentSex='Female'; window.supabaseReady=Promise.resolve();window.sb={auth:{getUser:async()=>({data:{user:{id:'synthetic'}}})},from:()=>({insert:async()=>({error:null})})}; location.hash='check'; show(); showMod('diabetes');}""")
  page.wait_for_timeout(150);page.evaluate("showMod('diabetes')");page.locator('#scanFab').click();assert page.locator('#scan').is_visible();page.locator('#scanInput').set_input_files(str(ROOT/'test_reports/diabetes_test.png'));assert page.locator('#scanRun').is_enabled()
  page.locator('#scanView').click();assert page.locator('#scanPreview').is_visible();assert page.locator('#scanImg').evaluate("el=>getComputedStyle(el).objectFit")=='contain'
  with page.expect_download() as d: page.locator('#scanDownload').click()
  assert d.value.suggested_filename=='diabetes_test.png';assert Path(d.value.path()).read_bytes()==(ROOT/'test_reports/diabetes_test.png').read_bytes()
  page.locator('#scanView').click();page.locator('#scanRun').click();page.get_by_text('7 / 7 report fields extracted').wait_for(timeout=30000)
  page.locator('.scan-review input').check();page.locator('.scan-apply').click();assert not page.locator('#scan').is_visible()
  expected={'preg':'2','glucose':'168','bp':'86','skin':'32','ins':'145','bmi':'31.4','ped':'0.627'}
  for k,v in expected.items(): assert page.locator('#diabetes_'+k).input_value()==v
  page.on('dialog',lambda dialog:dialog.accept());page.locator('#f-diabetes .run').click();page.locator('#r-diabetes .rpct').wait_for();scanned=page.locator('#r-diabetes .rpct').inner_text();assert scanned=='86%',scanned
  # Repeat with manual values in the same existing form and no scanner state.
  page.evaluate("delete scannedForms.diabetes");
  for k,v in expected.items(): page.locator('#diabetes_'+k).fill(v)
  with page.expect_response(lambda r:r.url.endswith('/api/predict-diabetes')) as manual:page.locator('#f-diabetes .run').click()
  assert manual.value.json()['risk_probability']==85.5;assert page.locator('#r-diabetes .rpct').inner_text()==scanned
  page.locator('#scanFab').click();page.locator('#scanInput').set_input_files(str(ROOT/'test_reports/diabetes_test.png'));page.evaluate("document.getElementById('pAge').value=21");page.locator('#scanRun').click();page.get_by_text('7 / 7 report fields extracted').wait_for(timeout=30000);assert page.locator('.scan-review input').is_disabled();assert page.locator('.scan-apply').is_disabled()
  print('PASS: upload, uncropped preview, original download, backend extraction, verification, form application, diabetes prediction parity, demographic mismatch block. UI rounds 85.5% to 86%.')
  browser.close()
finally:
 for p in reversed(procs):p.terminate();p.wait(timeout=10)
