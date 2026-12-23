--!nonstrict
manifest {
    apiVersion = 2,
    name = "Generation-Safe Puzzle Manager",
    version = "1.0.0",
    author = "274bot",
    description = "Slides puzzle pieces under strict generation checks and closes the puzzle widget on exit.",
    category = "Clue",
    tags = { "puzzle", "interface", "clue", "generation" },
    settings = {
        maxMoves = { type = "number", default = 3, min = 1, max = 12, label = "Max slides" },
        closeButton = { type = "number", default = 6985, min = 1, max = 65535, label = "Close button id" },
    },
    capabilities = {},
}

local totalSlides = 0
local lastGen = 0

return {
    tick = function(api: Api)
        local maxMoves = math.floor(api.settings.num("maxMoves", 3))
        local closeBtn = math.floor(api.settings.num("closeButton", 6985))

        for step = 1, maxMoves do
            local board = api.puzzle.board()
            if not board or #board.items == 0 then
                api.stop("puzzle board closed early")
            end
            lastGen = board.generation
            local piece = board.items[((step - 1) % #board.items) + 1]
            api.puzzle.move(piece.id, piece.slot, board.component_id, board.generation)
            totalSlides += 1
            api.wait()
        end

        api.interface.button(closeBtn)
        api.wait()
        api.stop("puzzle batch complete")
    end,

    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(24, 16, 30, 0.85)"
        ctx:fillRect(10, 10, 215, 44)
        ctx.fillStyle = "#f48fb1"
        ctx.font = "12px monospace"
        ctx:fillText("Slides: " .. tostring(totalSlides) .. "  Gen: " .. tostring(lastGen), 18, 36)
    end,

    onStop = function(reason: string)
        api.log("puzzle manager stopped:", reason, "slides=" .. tostring(totalSlides))
    end,
}
