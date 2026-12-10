# Bench2Evidence (AAAI-27 Bridge): checklist

**Hold this submission until the CALE-AI organizer approves concurrent submission** (or you withdraw from CALE-AI).

Venue facts, re-read on 28 November 2026 from https://bench-to-evidence.github.io:

- Due **1 December 2026, anywhere on Earth** (2 December, 3:59 am PST).
- **Submit as a short paper (2 to 4 pages).** The PDF is 4 pages with the references included, so it fits whether or
  not references count. The page does not say whether they do.
- AAAI-27 format. Non-archival: "published work is welcome". Anonymity, AI policy, and checklists are not stated. The
  paper is anonymous.
- Submission through OpenReview. New profiles without an institutional email can take time to be approved.
- AAAI-27 registration is required for accepted submissions. In person, 16 to 17 February 2027, Montreal.

**Fit: moderate.** The listed topics include whether scorers measure what they claim, and case studies from any domain.
The Bridge is built around AI agents, and this paper has none. It says that transfer to agents was not tested.

## Build

```powershell
python workshop/ws_numbers.py
```

```powershell
python workshop/build.py b2e
```

```powershell
python workshop/package.py b2e
```

Upload `workshop/submission/b2e/Anonymous.pdf`.

## Before submitting (authors)

1. Create the OpenReview profile.
2. Get the CALE-AI organizer's answer.
3. Do the author pass (`author_pass_caleai.md`), confirm the AI-use paragraph, and open each reference at its source.
4. Say wherever TMLR asks that a non-archival workshop version is under review, if you submit both.
5. Check the final PDF's page count, fonts, and metadata.
