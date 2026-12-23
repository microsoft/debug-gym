from debug_gym.gym.entities import Observation
from debug_gym.gym.terminals.terminal import UnrecoverableTerminalError
from debug_gym.gym.tools.tool import EnvironmentTool
from debug_gym.gym.tools.toolbox import Toolbox
from debug_gym.gym.utils import show_line_number
from debug_gym.gym.workspace import WorkspaceReadError


@Toolbox.register()
class ViewTool(EnvironmentTool):
    name: str = "view"
    examples = [
        """Use view with `path`: "main.py" to show the content of 'main.py' in the root. The content will be annotated with line numbers and current breakpoints because include_line_numbers_and_breakpoints is true by default.""",
        """Use view with `path`: "utils/vector.py" and `include_line_numbers_and_breakpoints`: true to show the content of 'vector.py' in the 'utils' subdirectory, annotated with line numbers and current breakpoints.""",
        """Use view with `path`: "src/util.py" and `include_line_numbers_and_breakpoints`: false to show the content of 'util.py' without line numbers or breakpoints.""",
        """Use view with `path`: "funcs/helper.py", `start`: 6, and `end`: 24 to show lines 6 to 24 of 'helper.py', annotated with line numbers and current breakpoints.""",
        """Use view with `path`: "src/main.py" and `start`: 514 to show the content of 'main.py' starting from line 514 to the end of the file.""",
    ]
    description = (
        "Specify a file path to view its content. The file path should be relative to the root directory of the repository."
        + "\nExamples (for demonstration purposes only, you need to adjust the tool calling format according to your specific syntax):\n"
        + "\n".join(examples)
    )
    arguments = {
        "path": {
            "type": ["string"],
            "description": "The path to the file to be viewed. The path should be relative to the root directory of the repository.",
        },
        "start": {
            "type": ["number", "null"],
            "description": "The starting line number (1-based, inclusive) to view. If not provided, starts from the beginning.",
        },
        "end": {
            "type": ["number", "null"],
            "description": "The ending line number (1-based, inclusive) to view. If not provided, shows until the end of the file.",
        },
        "include_line_numbers_and_breakpoints": {
            "type": ["boolean", "null"],
            "description": "Whether to annotate the file content with line numbers and current breakpoints before each line of code. For example, a line can be shown as 'B  426         self.assertEqual(CustomUser._default_manager.count(), 0)', where 'B' indicates a breakpoint before this line of code. '426' is the line number. This argument is optional and defaults to True. If set to False, the file content will be shown without line numbers and breakpoints.",
        },
    }

    def __init__(self, max_chars: int | None = 256_000):
        """
        Args:
            max_chars (int | None): Maximum number of characters of file content
                (including line-number annotations) a single view may return.
                Larger views are refused with guidance to request a smaller line
                range, so one oversized file cannot flood the agent's context.
                Set to None or 0 to disable the limit.
        """
        super().__init__()
        self.max_chars = max_chars

    def use(
        self,
        environment,
        path: str,
        start: int | str | None = None,
        end: int | str | None = None,
        include_line_numbers_and_breakpoints: bool = True,
    ) -> Observation:
        new_file = path.strip()
        if not new_file:
            return Observation(
                self.name, "Invalid file path. Please specify a valid file path."
            )

        # RepoEnv.read_file raises WorkspaceReadError if the file
        # does not exist, is not accessible, or is outside the working directory
        try:
            file_content = environment.workspace.read_file(new_file)
        except WorkspaceReadError as e:
            return Observation(self.name, f"View failed. Error message:\n{str(e)}")
        except UnrecoverableTerminalError:
            # Re-raise terminal errors for agent replay mechanism
            raise
        except Exception as e:
            # Catch other unexpected exceptions and return a user-friendly message
            return Observation(
                self.name,
                f"View failed due to an unexpected error: {type(e).__name__}: {str(e)}",
            )
        file_lines = file_content.splitlines()

        if not file_lines:
            return Observation(self.name, f"The file `{new_file}` is empty.")

        # Cast start and end to integers if they are strings
        try:
            start = int(start) if start is not None else None
            end = int(end) if end is not None else None
        except ValueError:
            return Observation(
                self.name,
                "Invalid line number. Start and end line numbers should be integers.",
            )

        # Convert 1-based line numbers to 0-based indices
        s = (start - 1) if start is not None else 0
        e = min(end, len(file_lines)) if end is not None else len(file_lines)

        # Validate indices
        if s < 0 or s >= len(file_lines):
            return Observation(
                self.name,
                f"Invalid start index: `{start}`. It should be between 1 and {len(file_lines)}.",
            )
        if e < 0 or e > len(file_lines):
            return Observation(
                self.name,
                f"Invalid end index: `{end}`. It should be between 1 and {len(file_lines)}.",
            )
        if s + 1 > e:  # end is inclusive, so we check s + 1
            return Observation(
                self.name,
                f"Invalid range: start index `{start}` is greater than end index `{end}`.",
            )

        selected_lines = file_lines[s:e]
        display_content = "\n".join(selected_lines)

        breakpoints_message = ""
        if include_line_numbers_and_breakpoints:
            display_content = show_line_number(
                display_content,
                code_path=environment.workspace.resolve_path(new_file),
                environment=environment,
                start_index=s + 1,
            )
            if environment.current_breakpoints_state:
                breakpoints_message = (
                    " B indicates breakpoint before a certain line of code."
                )

        if self.max_chars and len(display_content) > self.max_chars:
            num_selected = e - s
            lines_that_fit = max(
                1, num_selected * self.max_chars // len(display_content)
            )
            return Observation(
                self.name,
                f"View of `{new_file}` lines {s + 1}-{e} of {len(file_lines)} total lines "
                f"was not shown: the content is {len(display_content)} characters, "
                f"which exceeds the maximum of {self.max_chars} characters. "
                f"Use `start` and `end` to view a smaller range "
                f"(about {lines_that_fit} lines fit), "
                f"or search for the specific content you need (e.g., with grep).",
            )

        line_numbers = (
            f" lines {s + 1}-{e} of {len(file_lines)} total lines."
            if len(file_lines) > 0
            else ""
        )
        obs = (
            f"Viewing `{new_file}`,{line_numbers}{breakpoints_message}"
            f"\n\n```\n{display_content}\n```\n\n"
        )
        return Observation(self.name, obs)
