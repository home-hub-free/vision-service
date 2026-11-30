"""People roster + admin labeling (§4.3/§6) — "label everyone by default id, surface
with faces, so the admin can label."

Every detected person is auto-labelled with a default id (`guest:N`) + a friendly
"Person N" label + a captured face thumbnail (see gallery). This module surfaces that
roster and lets the **admin** (any authenticated household member — flat household
model) name a person or promote them into a household member's face gallery.

  GET    /people                    — EVERY labelled person (household + guests) + faces
  GET    /people/review             — the "Is this you?" queue (tiers; auto-heals on read)
  POST   /people/review/triage      — {apply?, budget_s?} → list/discard unidentifiable cards [auth]
  GET    /guests?recurring=1        — guest clusters only (back-compat)
  POST   /guests/{id}/promote       — {user_id, name} → into a household member's gallery   [auth]
  POST   /guests/{id}/name          — {name} → name a guest WITHOUT promoting (stays guest) [auth]
  POST   /guests/{id}/merge         — {into} → fold this cluster into a NAMED guest         [auth]
  POST   /guests/{id}/reject        — {user_id} → "not me/them": never suggest that identity [auth]
  DELETE /guests/{id}               — discard a cluster                                      [auth]

The face thumbnails are served by GET /faces/thumb/{id} (see enroll.py).
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Body, Header, HTTPException

from ..hub_client import require_user
from ..state import gallery

router = APIRouter()


@router.get("/people")
def people():
    """Every labelled person — household members + every detected guest cluster — each
    with its default label + a `thumb` URL (when a face was captured). The dashboard
    People panel renders this so the admin can put names to faces."""
    out = []
    for p in gallery.people():
        out.append({**p, "thumb": f"faces/thumb/{p['id']}" if p.get("has_thumb") else None})
    return {"people": out}


@router.get("/people/review")
def people_review():
    """The review queue for the dashboard's "Is this you?" card stack. Every
    unpromoted, unnamed cluster bucketed by confidence tier — `suggest` cards carry
    the member the system thinks it is; `unknown` cards go to everyone. Clusters that
    clear the autoheal threshold are merged into their member as a side effect
    and reported under `healed` (never shown as cards)."""
    result = gallery.review_queue()
    for card in result["queue"]:
        if card.get("capture_id"):   # a camera face offered as a profile photo: its archived crop
            card["thumb"] = f"faces/captures/{card['capture_id']}/image"
        else:
            card["thumb"] = f"faces/thumb/{card['guest_id']}" if card.get("has_thumb") else None
    return result


@router.post("/faces/captures/{capture_id}/anchor")
def answer_profile_photo(capture_id: int, user_id: Optional[str] = Body(None, embed=True),
                         authorization: Optional[str] = Header(None)):
    """The answer to a "profile photo" card. With the member the photo was offered for:
    it becomes one more photo of their face profile. With anybody else, or nobody: it
    is never offered again. Nothing is added to a profile without this call."""
    require_user(authorization)
    if user_id and gallery.add_camera_anchor(capture_id, user_id):
        return {"ok": True, "capture_id": capture_id, "added": True, "user_id": user_id}
    gallery.reject_camera_anchor(capture_id)
    return {"ok": True, "capture_id": capture_id, "added": False}


@router.get("/faces/{user_id}/camera-anchors")
def list_camera_anchors(user_id: str):
    return {"anchors": gallery.camera_anchors(user_id)}


@router.delete("/faces/camera-anchors/{anchor_id}")
def remove_camera_anchor(anchor_id: int, authorization: Optional[str] = Header(None)):
    require_user(authorization)
    if not gallery.remove_camera_anchor(anchor_id):
        raise HTTPException(status_code=404, detail="camera profile photo not found")
    return {"ok": True, "anchor_id": anchor_id}


@router.post("/people/review/triage")
def review_triage(apply: bool = Body(False, embed=True),
                  budget_s: float = Body(15.0, embed=True),
                  authorization: Optional[str] = Header(None)):
    """The banner's "Clean up" button. A months-old backlog is mostly crops no
    human can identify (no detectable face, too small, blurry, turned away) — the
    same faces the identity gate would never use. Dry run (default) re-judges each
    queued thumbnail, caching verdicts, within `budget_s` seconds and reports what it
    would discard; the dashboard keeps calling until `complete`, shows the count, and
    only then sends `apply: true` to delete them. Recurring clusters are never
    touched. Auth-gated like every other labeling write."""
    require_user(authorization)
    return gallery.triage_review(apply=apply, budget_s=max(1.0, min(60.0, budget_s)))


@router.get("/guests")
def guests(recurring: bool = False):
    return {"guests": gallery.guests(recurring_only=recurring)}


@router.post("/guests/{guest_id}/promote")
def promote(guest_id: str, user_id: str = Body(..., embed=True),
            name: Optional[str] = Body(None, embed=True),
            authorization: Optional[str] = Header(None)):
    require_user(authorization)  # admin-gated labeling
    if not gallery.promote_guest(guest_id, user_id, name):
        raise HTTPException(status_code=404, detail="guest not found")
    return {"ok": True, "guest_id": guest_id, "promoted_to": user_id}


@router.post("/guests/{guest_id}/name")
def name_guest(guest_id: str, name: str = Body(..., embed=True),
               authorization: Optional[str] = Header(None)):
    require_user(authorization)  # admin-gated labeling
    if not gallery.name_guest(guest_id, name):
        raise HTTPException(status_code=404, detail="guest not found")
    return {"ok": True, "guest_id": guest_id, "name": name}


@router.post("/guests/{guest_id}/merge")
def merge(guest_id: str, into: str = Body(..., embed=True),
          authorization: Optional[str] = Header(None)):
    """Confirming "yes, that's <named guest>" folds this cluster into them —
    sighting-weighted centroid merge, so the guest keeps getting recognised across
    angles/visits instead of respawning as a new "Person N"."""
    require_user(authorization)
    if gallery.merge_guests(guest_id, into) is None:
        raise HTTPException(status_code=404, detail="guest not found")
    return {"ok": True, "guest_id": guest_id, "merged_into": into}


@router.post("/guests/{guest_id}/reject")
def reject(guest_id: str, user_id: str = Body(..., embed=True),
           authorization: Optional[str] = Header(None)):
    """A member answered "No" to an "Is this you / is this them?" card — the cluster
    is never suggested to (or auto-healed into) that member again."""
    require_user(authorization)
    if not gallery.reject_suggestion(guest_id, user_id):
        raise HTTPException(status_code=404, detail="guest not found")
    return {"ok": True, "guest_id": guest_id, "rejected_user_id": user_id}


@router.delete("/guests/{guest_id}")
def forget_guest(guest_id: str, authorization: Optional[str] = Header(None)):
    require_user(authorization)  # admin-gated
    gallery.forget_guest(guest_id)
    return {"ok": True, "guest_id": guest_id}
