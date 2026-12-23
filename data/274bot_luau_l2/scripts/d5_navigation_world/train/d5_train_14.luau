--!nonstrict
manifest {
    apiVersion = 2,
    name = "Quest NPC Dialogue Tree",
    version = "1.1.0",
    author = "274bot",
    description = "Walks to an NPC, steps through a scripted dialogue tree, and confirms a widget button.",
    category = "Interaction",
    tags = { "dialog", "npc", "interface", "quest" },
    settings = {
        npcName = { type = "string", default = "Banker", label = "NPC name" },
        firstAnswer = { type = "number", default = 1, min = 1, max = 5, label = "First choice" },
        secondAnswer = { type = "number", default = 2, min = 1, max = 5, label = "Second choice" },
        confirmWidget = { type = "number", default = 4885, min = 1, max = 65535, label = "Confirm button" },
    },
    capabilities = {},
}

local stepsCompleted = 0

return {
    tick = function(api: Api)
        local npcName = api.settings.str("npcName", "Banker")
        local rows = api.npcs({ name = npcName, radius = 18 })
        if #rows == 0 then
            api.stop("missing npc: " .. npcName)
        end

        local npc = rows[1]
        local w = api.walk.near(npc.tile.x, npc.tile.z, npc.tile.level, 2)
        if not w.ok then
            api.stop("approach failed for " .. npc.name)
        end

        api.interact.npc(npc.name, "Talk-to", npc.index)
        api.wait()
        stepsCompleted = 1

        api.dialog.continue()
        api.wait()
        api.dialog.answer(math.floor(api.settings.num("firstAnswer", 1)))
        api.wait()
        stepsCompleted = 2

        api.dialog.continue()
        api.wait()
        api.dialog.answer(math.floor(api.settings.num("secondAnswer", 2)))
        api.wait()
        stepsCompleted = 3

        api.interface.button(math.floor(api.settings.num("confirmWidget", 4885)))
        api.wait()
        stepsCompleted = 4
        api.stop("dialogue tree completed")
    end,

    onStop = function(reason: string)
        api.log("dialogue runner stopped:", reason, "steps=" .. tostring(stepsCompleted))
    end,
}
