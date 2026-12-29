# Sokol V4 line language tags

From the repository root, reuse the distribution and frozen images from the AppKit comparison.

```sh
python3 -IB benchmarks/appkit/languages.py "$dist" --fresh "$work/generated" -o "$work/languages.json"
```

This separate quality pass reads each screen once with the standard Core ML reader. It uses the same one-to-one geometry matching as the main comparison. The first fraction measures correct language codes among matched boxes, even when the transcription is wrong. The second requires a matched box, NFC-exact text and the intended language code, with all labels in the denominator.

| Screens | Correct tag / matched | Joint hits / labels |
| --- | ---: | ---: |
| English | 489/490 | 437/492 |
| Russian | 492/492 | 444/492 |
| English and Russian | 492/492 | 443/492 |
| All 24 languages together | 678/696 | 677/696 |
| **All screens** | **2,151/2,170 (99.12%)** | **2,001/2,172 (92.13%)** |

The reader returned 2,321 predictions, of which 151 were unpaired. Two labels lacked a matching box. Headers, buttons and all 830 matched lines marked ambiguous count. No matched line returned `und` or `mul`. Both codes would count as errors on these single-language labels.

All 19 tag errors occurred on correctly transcribed lines. Two English controls accounted for 12 errors across repeated layouts. “Edit label” was tagged Indonesian six times and “Localized labels” Romanian six times. Four Portuguese strings were tagged Spanish. One, “Imprimir esta página”, is also valid Spanish. The score uses the language intended by the generator. See [the JSON report](languages.json) for each reference language, the complete confusion counts and example strings.
