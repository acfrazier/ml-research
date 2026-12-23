--!nonstrict
manifest {
    apiVersion = 2,
    name = "Courtyard Escort and Gate Entry",
    version = "1.0.0",
    author = "274bot",
    description = "Meets a teammate player, clears guard dialogue, and opens the courtyard gate by id.",
    category = "Interaction",
    tags = { "player", "npc", "gate", "dialog" },
    settings = {
        partner = { type = "string", default = "carol", label = "Partner player" },
        guideNpc = { type = "string", default = "Guard", label = "Courtyard NPC" },
    },
    capabilities = {},
}

local HUB = { x = 3224, z = 3219, level = 0 }

return {
    tick = function(api: Api)
        local partner = api.settings.str("partner", "carol")
        local guideName = api.settings.str("guideNpc", "Guard")

        local arrival = api.walk.near(HUB.x, HUB.z, HUB.level, 2)
        if not arrival.ok then
            api.stop("failed to reach courtyard hub")
        end

        api.interact.player(partner, "Follow")
        api.wait()

        local npcs = api.npcs({ name = guideName, radius = 14 })
        if #npcs > 0 then
            local npc = npcs[1]
            api.interact.npc(npc.name, "Talk-to", npc.index)
            api.wait()
            api.dialog.continue()
            api.wait()
            api.dialog.answer(1)
            api.wait()
        end

        local gates = api.locs({ name = "Gate", radius = 14 })
        if #gates > 0 then
            local gate = gates[1]
            api.interact.loc(gate.tile.x, gate.tile.z, gate.tile.level, "Open", gate.id)
            api.wait()
            api.log("opened courtyard gate id", gate.id)
        end

        api.stop("courtyard entry sequence finished")
    end,
}
