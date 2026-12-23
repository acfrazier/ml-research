--!nonstrict
manifest {
    apiVersion = 2,
    name = "Clue Slider and Wildy Extraction",
    version = "1.0.0",
    author = "274bot",
    description = "Performs a validated puzzle slide and inspects a wilderness return path to Edgeville.",
    category = "Clue",
    tags = { "puzzle", "wilderness", "routing", "extraction" },
    settings = {
        allowBankFetch = { type = "boolean", default = true, label = "Allow bank fetch" },
    },
    capabilities = {},
}

local EDGEVILLE = { x = 3094, z = 3493, level = 0 }

return {
    tick = function(api: Api)
        local board = api.puzzle.board()
        if board and #board.items > 0 then
            local p = board.items[1]
            api.puzzle.move(p.id, p.slot, board.component_id, board.generation)
            api.wait()
            api.log("slid clue piece", p.id, "gen=" .. tostring(board.generation))
        end

        local x, z, level = api.status.tile()
        if not x or not z or not level then
            api.wait()
            return
        end

        local bankFetch = api.settings.bool("allowBankFetch", true)
        api.route.inspect({ x = x, z = z, level = level }, EDGEVILLE, {
            allow_wilderness = true,
            allow_teleports = true,
            allow_bank_fetch = bankFetch,
            max_expansions = 5000,
        })
        api.wait()

        local plan = api.route.result()
        if not plan or not plan.ok then
            api.stop("extraction route unavailable: " .. (plan and plan.reason or "none"))
        end

        api.log("extraction ok", "ticks=" .. tostring(plan.ticks), "hops=" .. tostring(#plan.hops))
        local w = api.walk.to(EDGEVILLE.x, EDGEVILLE.z, EDGEVILLE.level, {
            allow_wilderness = true,
            allow_teleports = true,
            allow_bank_fetch = bankFetch,
        })
        api.stop(w.ok and "extracted to Edgeville" or "extraction walk failed")
    end,
}
