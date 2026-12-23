--!nonstrict
manifest {
    apiVersion = 2,
    name = "Post-Kill Squad Banking Sync",
    version = "1.0.0",
    author = "274bot",
    description = "Latches a banking phase, deposits loot, withdraws Sharks, and verifies restock signals.",
    category = "Team",
    tags = { "team", "bank", "sync", "restock" },
    settings = {
        withdrawAction = { type = "string", default = "Withdraw-10", label = "Withdraw action" },
    },
    capabilities = {},
}

local ROSTER = { "alice", "bob", "carol", "dave" }

return {
    tick = function(api: Api)
        if not api.team.join(ROSTER) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("team missing")
        end

        if st.isLeader then
            api.team.signal("phase", "banking", { scope = "team", latch = true })
        end

        local openRes = api.bank.openNearest()
        if openRes.status ~= "done" then
            api.stop("failed to open bank")
        end

        api.bank.depositAll()
        local sharks = api.bank.count("Shark") or 0
        if sharks > 0 then
            api.bank.withdraw("Shark", api.settings.str("withdrawAction", "Withdraw-10"))
            api.wait()
        end
        api.bank.close()

        api.team.signal("bank_sync", { restocked = true, bankSharks = sharks }, { scope = "member" })
        api.wait()

        local phase = api.team.get("phase", "team")
        local ownStage = api.team.get("stage")
        api.log("bank sync ok", "phase=" .. tostring(phase), "own=" .. tostring(ownStage), "sharks=" .. tostring(sharks))

        api.team.signal("bank_sync", nil)
        api.wait()
        api.stop("post-kill bank sync done")
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
