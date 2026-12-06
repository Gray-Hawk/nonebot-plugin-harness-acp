"""Opt-in plugin for the NB adapter's private Hermes ACP dialect."""


def register(ctx):
    from functools import partial

    from .server import wire
    from .system_prompt import SystemPrompts
    from . import turn_context

    turn_context.register(ctx)
    prompts = SystemPrompts(ctx) if callable(getattr(ctx, 'register_system_prompt_section', None)) else None
    editor_context = turn_context.EditorContext(ctx) if callable(getattr(ctx, 'register_hook', None)) else None
    ctx.register_platform_handler('api_server', partial(wire, prompts=prompts, editor_context=editor_context))
