"""Add Clerk identities alongside existing local accounts."""

import sqlalchemy as sa
from alembic import op

revision = "a2f6519dce19"
down_revision = "95763b0740c3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("users", sa.Column("clerk_user_id", sa.String(128), nullable=True))
    op.create_unique_constraint("uq_users_clerk_user_id", "users", ["clerk_user_id"])
    op.alter_column("users", "email", existing_type=sa.String(320), nullable=True)
    op.alter_column("users", "hashed_password", existing_type=sa.String(255), nullable=True)


def downgrade() -> None:
    op.alter_column("users", "email", existing_type=sa.String(320), nullable=False)
    op.alter_column("users", "hashed_password", existing_type=sa.String(255), nullable=False)
    op.drop_constraint("uq_users_clerk_user_id", "users", type_="unique")
    op.drop_column("users", "clerk_user_id")
