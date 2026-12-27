"""Licensed, taxonomically identified candidate photos for missing produce classes.

One photo per research-grade observation. Taxon identity does not establish
which edible plant part is visible: every image requires visual review. Uses <=1
API request/second and caches metadata for resumable collection.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import http.client
from pathlib import Path
import time
import threading
import urllib.error
import urllib.parse
import urllib.request

from prepare_expanded_dataset import Store, USER_AGENT, audit

# label: (scientific taxon, organ annotation or text constraint)
TAXA = {
    "ridge_gourd": ("Luffa acutangula", "fruit"),
    "ivy_gourd": ("Coccinia grandis", "fruit"),
    "apple_gourd": ("Benincasa fistulosa", "fruit"),
    "snake_gourd": ("Trichosanthes cucumerina", "fruit"),
    "sweet_potato": ("Ipomoea batatas", "tuber"),
    "taro_root": ("Colocasia esculenta", "corm"),
    "elephant_foot_yam": ("Amorphophallus paeoniifolius", "tuber"),
    "green_peas": ("Pisum sativum", "fruit"),
    "drumstick": ("Moringa oleifera", "fruit"),
    "french_beans": ("Phaseolus vulgaris", "fruit"),
    "cluster_beans": ("Cyamopsis tetragonoloba", "fruit"),
    "spinach": ("Spinacia oleracea", "leaf"),
    "fenugreek_leaves": ("Trigonella foenum-graecum", "leaf"),
    "mustard_greens": ("Brassica juncea", "leaf"),
    "bathua": ("Chenopodium album", "leaf"),
    "malabar_spinach": ("Basella alba", "leaf"),
    "papaya": ("Carica papaya", "fruit"),
    "grapes": ("Vitis vinifera", "fruit"),
    "indian_gooseberry": ("Phyllanthus emblica", "fruit"),
    "indian_jujube": ("Ziziphus mauritiana", "fruit"),
    "mulberry": ("Morus", "fruit"),
    "phalsa": ("Grewia asiatica", "fruit"),
    "sweet_lime": ("Citrus limetta", "fruit"),
    "plum": ("Prunus domestica", "fruit"),
    "peach": ("Prunus persica", "fruit"),
    "fig": ("Ficus carica", "fruit"),
    "ice_apple": ("Borassus flabellifer", "fruit"),
    "bael": ("Aegle marmelos", "fruit"),
    "wood_apple": ("Limonia acidissima", "fruit"),
    "kokum": ("Garcinia indica", "fruit"),
    "star_fruit": ("Averrhoa carambola", "fruit"),
    "ginger": ("Zingiber officinale", "rhizome"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--labels", nargs="*")
    parser.add_argument("--page", type=int, default=1,
                        help="1-based page of observations; later pages add distinct lower-ranked candidates")
    parser.add_argument("--quality-grade", choices=("research", "needs_id"), default="research",
                        help="Use needs_id only with image-by-image species and edible-part review")
    args = parser.parse_args()
    if not 1 <= args.limit <= 100:
        parser.error("--limit must be 1..100")
    if args.page < 1:
        parser.error("--page must be at least 1")
    args.work.mkdir(parents=True, exist_ok=True)
    cache = args.work / "inat-metadata"
    cache.mkdir(exist_ok=True)
    store = Store(args.work)
    previous_request = 0.

    def api(endpoint, params, key):
        nonlocal previous_request
        destination = cache / (key + ".json")
        if destination.exists():
            return json.loads(destination.read_text(encoding="utf-8"))
        request = urllib.request.Request("https://api.inaturalist.org/v1/" + endpoint + "?" + urllib.parse.urlencode(params),
                                         headers={"User-Agent": USER_AGENT})
        for attempt in range(5):
            wait = 1.1 - (time.monotonic() - previous_request)
            if wait > 0:
                time.sleep(wait)
            previous_request = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    result = json.load(response)
                break
            except urllib.error.HTTPError:
                raise  # Do not automatically retry a service rate limit.
            except (http.client.IncompleteRead, urllib.error.URLError, TimeoutError,
                    ConnectionResetError, ConnectionError):
                if attempt == 4:
                    raise
                # Transient DNS/network failures are common on long collection
                # runs. Back off without breaking the one-request-per-second
                # API limit; the cached responses make retries resumable.
                time.sleep(min(2 ** attempt, 16))
        destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    def normalized(name):
        return " ".join(name.replace("×", "").lower().split())

    try:
        for label, (scientific, organ) in TAXA.items():
            if args.labels and label not in args.labels:
                continue
            taxa = api("taxa/autocomplete", {"q": scientific, "per_page": 10}, label + "-taxon")
            match = next((t for t in taxa["results"] if normalized(t["name"]) == normalized(scientific)), None)
            if not match:
                print("No exact taxon", label, scientific, flush=True)
                continue
            params = {"taxon_id": match["id"], "quality_grade": args.quality_grade, "photos": "true",
                      "photo_license": "cc0,cc-by,cc-by-sa", "per_page": min(200, max(50, args.limit * 2)),
                      "order_by": "votes", "order": "desc", "page": args.page}
            # Organ annotations are sparse and may be attached at observation
            # level rather than verified for each photo. Keep taxon filtering,
            # but require visual confirmation of the edible part in review.
            grade_suffix = "" if args.quality_grade == "research" else f"-{args.quality_grade}"
            observations_key = (label + grade_suffix + "-observations-visual-review" if args.page == 1 else
                                f"{label}{grade_suffix}-observations-page-{args.page}-visual-review")
            observations = api("observations", params, observations_key)
            print(label, "licensed research-grade observations:", observations["total_results"], flush=True)
            count, selected = 0, []
            for observation in observations["results"]:
                entry = str(observation["id"])
                if ("iNaturalist", entry) in store.keys:
                    count += 1
                    continue
                if count + len(selected) >= args.limit:
                    break
                photo = next((p for p in observation.get("photos", [])
                              if p.get("license_code") in {"cc0", "cc-by", "cc-by-sa"}), None)
                if not photo:
                    continue
                url = photo["url"].replace("http://", "https://").replace("/square.", "/medium.")
                hostname = urllib.parse.urlparse(url).hostname or ""
                if hostname not in {"static.inaturalist.org", "inaturalist-open-data.s3.amazonaws.com"}:
                    continue
                selected.append((observation, photo, url))
            stopped = threading.Event()

            def download(task):
                if stopped.is_set():
                    return 0
                observation, photo, url = task
                entry = str(observation["id"])
                try:
                    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                    with urllib.request.urlopen(request, timeout=45) as response:
                        payload = response.read(15_000_001)
                    if len(payload) > 15_000_000:
                        return 0
                    store.save(payload, {
                        "source": "iNaturalist", "entry": entry, "label": label,
                        "taxon_id": match["id"], "scientific_name": scientific,
                        "photo_id": photo["id"], "source_url": observation["uri"], "download_url": url,
                        "license": photo["license_code"], "author": photo.get("attribution", ""),
                        "photographer": observation["user"]["login"],
                        "group": "iNat:" + observation["user"]["login"],
                        "capture_group": "iNat:" + observation["user"]["login"],
                        "label_status": "needs_visual_review", "organ_to_confirm": organ,
                    })
                    return 1
                except urllib.error.HTTPError as error:
                    if error.code in {429, 503}:
                        stopped.set()
                        return 0
                    print("Photo failed", label, entry, error.code, flush=True)
                except Exception as error:
                    print("Photo failed", label, entry, str(error), flush=True)
                return 0
            # API metadata is still limited to <=1 request/second. Photo bytes use
            # four bounded downloads; the dataset remains far below media quotas.
            with ThreadPoolExecutor(max_workers=4) as executor:
                count += sum(executor.map(download, selected))
            print(label, count, "candidate photos; none auto-approved", flush=True)
            if stopped.is_set():
                print("Photo service busy; stopped without retrying.", flush=True)
                break
    except urllib.error.HTTPError as error:
        if error.code in {429, 503}:
            print("Service rate limit/busy; stopped. Rerun later to resume cached progress.", flush=True)
        else:
            raise
    finally:
        audit(args.work)


if __name__ == "__main__":
    main()
