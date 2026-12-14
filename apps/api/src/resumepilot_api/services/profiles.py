"""Reading and saving the candidate's profile (domain/profile.py)."""

import logging
import uuid

from pydantic import ValidationError
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from resumepilot_api.adapters.orm import UserProfile
from resumepilot_api.domain.profile import Profile

log = logging.getLogger(__name__)


def to_profile(row: UserProfile | None) -> Profile | None:
    if row is None:
        return None
    try:
        return Profile(name=row.name, email=row.email, phone=row.phone, linkedin=row.linkedin,
                       github=row.github, education=row.education or [])
    except ValidationError:
        # A row written under older rules: the build goes on with the uploaded files' details.
        log.warning("Stored profile for user %s no longer validates", row.user_id, exc_info=True)
        return None


async def load_profile(db: AsyncSession, user_id: uuid.UUID) -> Profile | None:
    return to_profile(await db.get(UserProfile, user_id))


async def save_profile(db: AsyncSession, user_id: uuid.UUID, profile: Profile) -> Profile:
    values = profile.model_dump(mode="json")
    await db.execute(
        insert(UserProfile).values(user_id=user_id, **values)
        .on_conflict_do_update(index_elements=[UserProfile.user_id], set_=values)
    )
    await db.commit()
    return profile
