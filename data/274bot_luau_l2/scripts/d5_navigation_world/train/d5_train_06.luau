--!nonstrict
manifest {
    apiVersion = 2,
    name = "Clue Puzzle Stepper",
    version = "1.0.0",
    author = "274bot",
    description = "Inspects an open treasure-trail slider puzzle and slides a validated piece.",
    category = "Clue",
    tags = { "puzzle", "clue", "slider" },
    settings = {
        maxMoves = {
            type = "number",
            default = 2,
            min = 1,
            max = 10,
            label = "Moves per run",
        },
    },
    capabilities = {},
}

local movesSent = 0

return {
    tick = function(api: Api)
        local limit = math.floor(api.settings.num("maxMoves", 2))
        local board = api.puzzle.board()
        if not board or board.size <= 0 then
            api.stop("no open puzzle board")
        end

        if #board.items == 0 then
            api.stop("puzzle board has no pieces")
        end

        local idx = (movesSent % #board.items) + 1
        local piece = board.items[idx]
        api.log(
            "sliding puzzle piece",
            "tick=" .. tostring(api.status.tick()),
            "id=" .. tostring(piece.id),
            "slot=" .. tostring(piece.slot),
            "gen=" .. tostring(board.generation)
        )
        api.puzzle.move(piece.id, piece.slot, board.component_id, board.generation)
        movesSent += 1
        api.wait()

        if movesSent >= limit then
            api.stop("completed puzzle step batch")
        end
    end,

    onPaint = function(ctx: PaintContext)
        local board = api.puzzle.board()
        ctx.fillStyle = "rgba(15, 20, 32, 0.85)"
        ctx:fillRect(12, 12, 220, 52)
        ctx.fillStyle = "#ffe082"
        ctx.font = "12px monospace"
        local gen = board and board.generation or 0
        local cnt = board and #board.items or 0
        ctx:fillText("Puzzle gen=" .. tostring(gen) .. " pieces=" .. tostring(cnt), 20, 32)
        ctx:fillText("Moves sent: " .. tostring(movesSent), 20, 50)
    end,
}
