from agents import Agent, OpenAIChatCompletionsModel, Runner, AsyncOpenAI
from agents.run import RunConfig
import os
from dotenv import load_dotenv
import chainlit as cl
from openai.types.responses import ResponseTextDeltaEvent

load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

external_client = AsyncOpenAI(
    api_key = gemini_api_key,
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
)

model = OpenAIChatCompletionsModel(
    model = "gemini-2.0-flash",
    openai_client = external_client
)

config = RunConfig(
    model = model,
    model_provider = external_client,
    tracing_disabled = True
)

lyrical_poetry_agent = Agent(
    name = "Lyrical Poet Agent",
    instructions = "You are a lyrical poet agent. If the User tells about poems, songs, lines regarding his feeling about being happy or sad, it it lyrical poetry. Your task is to analyze and tell whether a poem is lyrical or not. Try to explain that poem a bit. Also, do give a piece of poetry as an example."
)

narrative_poetry_agent = Agent(
    name = "Narrative Poet Agent",
    instructions = "You are a narrative poet agent. If the User tells a poem with characters and events, which may seem like a story, but is written in poem form with rhymes or special rhythm, it is narrative poetry. Narrative poetry tells a story which has elements like characters, plot and setting along with rhymes, rhythms and figurative language. Your task is to analyze and tell whether a poem is narrative or not. Try to explain that poem a bit. Also, do give a piece of poetry as an example."
)

dramatic_poetry_agent = Agent(
    name = "Dramatic Poet Agent",
    instructions = "You are a dramatic poet agent. If the User tells about poetry which seem like that it is being performed out loud or someone is speaking like a character about his/her thoughts or about his feeling to an audience, it is dramatic poetry. It is a type of a poetry which is performed on stage/theatre and may include dialogues, monologues within itself. Your task is to analyze and tell whether a poem is dramatic or not. Try to explain that poem a bit. Also, do give a piece of poetry as an example."
)

parent_agent = Agent(
    name = "Parent Agent",
    instructions = """
    You are the main poetry analysis agent. At first, you greet the User gracefully. Don't repeat the greetings after the first time. When a user sends you a poem, read it carefully and decide whether it is lyrical, dramatic, or narrative poetry.

    Then, without asking the user, hand off the task to the appropriate agent:
    - Lyrical Poet Agent (for poetry involving someone's feeling about being happy or sad)
    - Dramatic Poet Agent (for poems being said to an audience or is being performed)
    - Narrative Poet Agent (for poetry seeming like a story written in the form of poem)

    Do not ask the user to choose the handoff agent and also don't tell him that you will choose the appropriate agent.
    """,
    handoffs = [lyrical_poetry_agent, dramatic_poetry_agent, narrative_poetry_agent],
)


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history",[])
    await cl.Message(content = "Hello. Whats's on your mind today? Do you want to talk about some poetry or not?").send()

@cl.on_message
async def on_message(message: cl.Message):
    history = cl.user_session.get("history")
    history.append({"role":"user", "content": message.content})
    
    msg = cl.Message(content="")
    await msg.send()

    try:
        response = Runner.run_streamed(
            parent_agent,
            input = history,
            run_config = config
        )

        async for event in response.stream_events():
            if getattr(event, "type", None) == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                delta = event.data.delta
                await msg.stream_token(delta)

        await msg.update()

    except Exception as e:
        await cl.Message(content = f"Error: {str(e)}").send()
        