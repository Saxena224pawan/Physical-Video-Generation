"""Validate and export the simple guide and editable source bundle."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent


def main():
    facts=json.loads((HERE/'evidence/verified_facts.json').read_text())
    assert len(facts['references'])==24
    assert all(Path(r['path']).exists() for r in facts['references'])
    r=PdfReader(HERE/'main.pdf')
    text='\n'.join(p.extract_text() for p in r.pages)
    assert len(r.pages)==13, 'Recheck layout after any pagination change'
    assert '??' not in text
    assert all('['+ref['id']+']' in text for ref in facts['references'])
    assert 'Same dataset, two separate base models' in text
    log=(HERE/'main.log').read_text()
    assert 'Overfull \\hbox' not in log and 'Overfull \\vbox' not in log
    assert 'undefined' not in log.lower()
    out=HERE/'experiments_explained.pdf'
    shutil.copyfile(HERE/'main.pdf',out)
    files=[HERE/n for n in ['main.tex','references_paths.tex','inventory_table.tex','README.txt','build_evidence.py','export_pdf.py']]
    files+=list((HERE/'evidence').glob('*.json'))
    with zipfile.ZipFile(HERE/'experiment_guide_latex_source.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(HERE))
    (HERE/'verification.json').write_text(json.dumps({'pages':13,'explanation_pages':9,'path_reference_pages':4,'verified_paths':24,'pdf_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'checks':['all cited paths exist','factual assertions passed','references resolved','no overflowing lines or boxes'],'experiments_modified':False},indent=2)+'\n')
    print(json.dumps({'pdf':str(out),'pages':13,'explanation_pages':9,'reference_pages':4,'verified_paths':24,'source_zip':str(HERE/'experiment_guide_latex_source.zip')},indent=2))


if __name__=='__main__':main()
