"""Add JWT authentication and account status fields to user table.

Revision ID: 0001_add_jwt_auth
Revises:
Create Date: 2026-12-04 10:15:00
"""

from alembic import op
import sqlalchemy as sa


revision = "0001_add_jwt_auth"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("user", sa.Column("username", sa.String(length=80), nullable=True))
    op.add_column("user", sa.Column("email", sa.String(length=120), nullable=True))
    op.add_column("user", sa.Column("password_hash", sa.String(length=255), nullable=True))
    op.add_column(
        "user",
        sa.Column("role", sa.String(length=20), nullable=False, server_default="User"),
    )
    op.add_column(
        "user",
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("1")),
    )
    op.add_column("user", sa.Column("created_at", sa.DateTime(), nullable=True))

    op.create_index("uq_user_username", "user", ["username"], unique=True)
    op.create_index("uq_user_email", "user", ["email"], unique=True)

    # Backfill non-sensitive metadata for existing records without assigning fake password hashes
    op.execute("UPDATE user SET created_at = CURRENT_TIMESTAMP WHERE created_at IS NULL")
    op.execute(
        "UPDATE user SET role = 'Admin', username = COALESCE(username, 'demo_admin') "
        "WHERE phone_no = '+1-555-0199'"
    )
    op.execute(
        "UPDATE user SET username = COALESCE(username, 'demo_user') "
        "WHERE phone_no = '+1-555-0143'"
    )


def downgrade():
    op.drop_index("uq_user_email", table_name="user")
    op.drop_index("uq_user_username", table_name="user")

    op.drop_column("user", "created_at")
    op.drop_column("user", "is_active")
    op.drop_column("user", "role")
    op.drop_column("user", "password_hash")
    op.drop_column("user", "email")
    op.drop_column("user", "username")
