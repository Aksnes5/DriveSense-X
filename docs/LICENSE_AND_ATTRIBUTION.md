# Licenses and attribution

| Upstream | Published license | Integration in DriveSense-X |
| --- | --- | --- |
| BoxMOT v25.0.0, Mikel Broström and contributors | AGPL-3.0 | Optional same-process adapter to an independently acquired release |
| QDTrack, SysCV authors and contributors | Apache-2.0 | Separate baseline process using the original source and tools |
| TrackEval, Jonathon Luiten and contributors | MIT | Pinned optional reference evaluator |
| Ultralytics v8.3.203, Ultralytics and contributors | AGPL-3.0 for the pinned project source. The vendor offers separate Enterprise terms. | Optional same-process detector and training adapter with locally provided weights |
| BDD100K | BSD-3-Clause for the toolkit. The images and annotations have separate terms. | User-acquired data read by project-authored converters |

The public repository carries DriveSense-X source, experiment definitions, attribution, and pinned dependency references. Upstream source trees and archives, model files, datasets, and combined runtime distributions are excluded. Running the source acquisition command preserves each upstream `LICENSE` and the receipt for the exact release. [Third-party notices](../THIRD_PARTY_NOTICES.md)

The optional BoxMOT and Ultralytics integrations import their dependencies into the running process. A separate install or environment does not by itself settle the licensing obligations of a combined distribution or hosted deployment. Review the terms for the intended use, combined work, and chosen weights before distributing or deploying those components. No project-wide open-source license has been declared for DriveSense-X. [GitHub licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository) · [GNU licensing FAQ](https://www.gnu.org/licenses/gpl-faq.html#GPLPlugins) · [Ultralytics licensing](https://www.ultralytics.com/license)

[BoxMOT LICENSE](https://github.com/mikel-brostrom/boxmot/blob/857628343860db1ea48ea50db7a73c25b7a3be13/LICENSE) · [QDTrack LICENSE](https://github.com/SysCV/qdtrack/blob/c5b10472d7bdd3b9ab75255dd10e48e21f48c54f/LICENSE) · [TrackEval LICENSE](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/LICENSE) · [Ultralytics v8.3.203 LICENSE](https://github.com/ultralytics/ultralytics/blob/v8.3.203/LICENSE) · [BDD100K terms](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst)

## V1.2 integration

RF-DETR 1.12.1, DINOv2, SAM 2 and MOTIP use the Apache-2.0 code terms recorded in the source lock. Meta DINOv3 uses the custom DINOv3 License. The public DriveSense-X tree contains original adapters and source/weight references. The individual external checkpoint and dataset terms apply to copies held on the validation host. [Upstream audit](MODERN_VISION_UPSTREAM_AUDIT.md)
