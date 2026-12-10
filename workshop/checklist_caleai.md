# CALE-AI 2027: checklist

Venue facts, re-read on the evening of 27 November 2026 from https://caleai.github.io/ and
https://easychair.org/cfp/CALE-AI2027:

- **Abstract registration and paper are both due 27 November 2026.** The site says deadlines "use the AAAI-relevant
  timezone if later confirmed"; none is confirmed. No extension is announced. Do not count on anywhere-on-Earth.
- **Submit as a short paper / work-in-progress: up to 6 pages, references excluded** (both pages say 6). Full papers
  allow 8 (site) or 9 (EasyChair).
- AAAI format. Anonymity, AI policy, and required checklists are not stated. The paper is anonymous.
- Non-archival. **Permission for concurrently submitted work is stated for extended abstracts (2 pages) only.** For full
  and short papers nothing is said. This matters if the same work is also under review at TMLR or another workshop.
- Presentations are in person.
- Submission: https://easychair.org/my/conference?conf=caleai2027. Contact: the organizer address on the site.
- Topic: causal and longitudinal human effects of AI interventions. **Fit risk:** this paper has no deployed
  intervention and no human outcome. It says so.

## Build

```powershell
python workshop/ws_numbers.py
```

```powershell
python workshop/build.py caleai
```

```powershell
python workshop/package.py caleai
```

The first command stops if a sweep is incomplete or a sentence stops being true. The third refuses draft numbers.
**Never submit Draft.pdf.** Upload `workshop/submission/caleai/Anonymous.pdf`.

The data-composition numbers come from `workshop/data_audit.json`. To rebuild it (needs the CGMacros archive):

```powershell
python -m evaluation.cgmacros_audit
```

```powershell
python -m evaluation.omitted_terms
```

## Before submitting (authors)

1. Confirm the abstract is registered on EasyChair.
2. Decide the concurrent-submission question above, or ask the organizers.
3. Confirm that the AI-use paragraph describes what happened.
4. Open each reference at its source (`CITATIONS_VERIFIED_caleai.md`, written by `package.py`).
5. Rewrite in your own words the passages in `author_pass_caleai.md`.
6. Check the final PDF's page count, fonts, and metadata.
