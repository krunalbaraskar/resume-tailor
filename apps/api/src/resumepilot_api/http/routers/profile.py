from fastapi import APIRouter, HTTPException, status

from resumepilot_api.domain.profile import Profile
from resumepilot_api.http.dependencies import CurrentUser, DbDep
from resumepilot_api.services.profiles import load_profile, save_profile

router = APIRouter(prefix="/profile", tags=["profile"])


@router.get("", response_model=Profile)
async def get_profile(user: CurrentUser, db: DbDep) -> Profile:
    """404 until the user has filled in their profile (the web app then shows the form)."""
    profile = await load_profile(db, user.id)
    if profile is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No profile yet")
    return profile


@router.put("", response_model=Profile)
async def put_profile(body: Profile, user: CurrentUser, db: DbDep) -> Profile:
    """Create or replace the profile. Only name and email are required."""
    return await save_profile(db, user.id, body)
